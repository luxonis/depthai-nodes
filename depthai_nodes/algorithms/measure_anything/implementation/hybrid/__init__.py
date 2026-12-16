"""Hybrid detection with scene-local evidence reuse and unchanged v008 measurement."""

import math
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from typing import cast

import cv2
import numpy as np
from scipy import ndimage

from ..callbacks import CandidateResult, Components, Segment, project_points
from ..shape import create_components as frozen
from ..shape.partial_partition import PartialPartition
from .boundary import Boundary
from .fitting import measurement
from .foreground import ImageLayer, foreground
from .groups import children, spatial, split_cores
from .projection import cell_pixels, cell_tilt, radial_interval, window_rows
from .projection import eligible as grid_aligned
from .verification import FramedSites, Policy, Verifier, grid_coordinates, in_frame


def depth_raster(view, projection, scale):
    """Same padded grid and row-wise minima as Algorithm.full_scene_depth."""
    h, w = view.image.shape[:2]
    height, width = (h + scale - 1) // scale, (w + scale - 1) // scale
    x, y, z = projection.T
    u, v = x / scale, y / scale
    # Compare before casting. Truncation equals floor on this subset.
    # The last cell may extend beyond the image in either dimension.
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z > 0) & np.isfinite(z)
    cell = v[valid].astype(np.intp) * width + u[valid].astype(np.intp)
    depth = np.full(height * width, np.inf)
    np.minimum.at(depth, cell, z[valid])
    depth.flags.writeable = False
    return depth.reshape(height, width)


def project(xyz, view, *, cells=False, audit=None):
    """Runner perspective projection with an optional integer-cell path.

    Keep the pose transform at full length. Fuse calibration and sensor tilt only for
    bounded, cell-only blocks. Preserve the full Runner matrix shape for fallback rows
    to avoid changing rounding in the final row.
    """
    distortion = np.asarray(view.distortion_coefficients, dtype=np.float64)
    k = np.asarray(view.intrinsics)
    if audit is not None:
        audit.update(vectorized=0, ambiguous=0, original=len(xyz))
    if (
        not len(xyz)
        or view.distortion_model.casefold() != "perspective"
        or distortion.size not in (4, 5, 8, 12, 14)
        or not np.array_equal(k[2], [0.0, 0.0, 1.0])
    ):
        return project_points(xyz, view)
    pose = np.asarray(view.scene_to_camera_mm)
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.asarray(xyz, dtype=np.float64)
        if np.array_equal(pose[:3], np.eye(3, 4)):
            # An identity pose still needs independent, writable storage.
            camera = points.copy(order="C")
        else:
            camera = points @ pose[:3, :3].T
            camera += pose[:3, 3]
    if not np.isfinite(camera).all() or camera[:, 2].min() <= 0:
        return project_points(xyz, view)
    fallback = []
    zero, identity = np.zeros(3), np.eye(3)
    tilt = cell_tilt(camera, distortion, k) if cells else None
    matrix = k @ tilt if tilt is not None else None
    for start in range(0, len(xyz), 32768):
        rows = slice(start, start + 32768)
        if matrix is not None:
            result = cell_pixels(camera[rows], distortion, k, matrix)
            if result is not None:
                camera[rows, 0], camera[rows, 1], count = result
                if audit is not None:
                    audit["vectorized"] += len(result[0]) - count
                    audit["ambiguous"] += count
                    audit["original"] -= len(result[0])
                continue
        if not fallback:
            normalized = np.zeros((len(xyz), 2))
        fallback.append(rows)
        output = normalized[rows].reshape(-1, 1, 2)
        image, jacobian = cv2.projectPoints(
            camera[rows], zero, zero, identity, distortion, output
        )
        if image is not output:
            output[:] = image
        del jacobian
    if fallback:
        with np.errstate(over="ignore", invalid="ignore"):
            pixels = normalized @ k[:, :2].T
            # Keep the matrix shape but add the principal point only where
            # the result is used. Camera depth remains in the third column.
            for rows in fallback:
                np.add(pixels[rows, :2], k[:2, 2], out=camera[rows, :2])
    if fallback and not np.isfinite(camera).all():
        if audit is not None:
            audit.update(vectorized=0, ambiguous=0, original=len(xyz))
        return project_points(xyz, view)
    return camera


class SecondaryView:
    """Single-worker view.

    Delay distortion until a row or depth window is used.
    """

    def __init__(self, xyz, view, scale):
        self.xyz = xyz
        self.view = view
        self.scale = scale
        self.camera = self.rays = self.full = None
        self.remaining = len(xyz) // 2

    def prepare(self):
        view = self.view
        self.k = np.asarray(view.intrinsics)
        self.d = np.asarray(view.distortion_coefficients, dtype=np.float64)
        if (
            view.distortion_model.casefold() != "perspective"
            or self.d.shape != (14,)
            or not np.array_equal(self.k[2], [0.0, 0.0, 1.0])
            or min(self.k[0, 0], self.k[1, 1]) < 32
            or max(view.image.shape[:2]) > 16384
        ):
            return False
        pose = np.asarray(view.scene_to_camera_mm)
        with np.errstate(over="ignore", invalid="ignore"):
            camera = self.xyz @ pose[:3, :3].T
            camera += pose[:3, 3]
        tilt = cell_tilt(camera, self.d, self.k)
        if tilt is None or not np.isfinite(camera).all():
            return False
        self.matrix = self.k @ tilt
        self.camera = camera
        return True

    def complete(self):
        if self.full is None:
            self.camera = self.rays = None
            self.full = project(self.xyz, self.view, cells=True)
            self.depth = depth_raster(self.view, self.full, self.scale)
        return self.full, self.depth

    def image_probe(self, rows):
        """Project just the proposed rows, without preparing scene depth."""
        return project(self.xyz.take(rows, axis=0), self.view, cells=True)

    def __getitem__(self, rows):
        self.remaining -= len(rows)
        if (
            self.full is None
            and self.remaining > 0
            and (self.camera is not None or self.prepare())
        ):
            block = np.take(cast(np.ndarray, self.camera), rows, axis=0)
            if not len(block):
                return block
            projected = cell_pixels(block, self.d, self.k, self.matrix)
            if projected is not None:
                block[:, 0], block[:, 1] = projected[:2]
                return block
        return self.complete()[0].take(rows, axis=0)

    def window(self, region):
        if self.full is not None:
            return self.depth[region]
        # All window requests follow a successful row projection.
        if self.rays is None:
            self.radial = radial_interval(self.d)
            inv = 1.0 / cast(np.ndarray, self.camera)[:, 2]
            x, y = (
                cast(np.ndarray, self.camera)[:, 0] * inv,
                cast(np.ndarray, self.camera)[:, 1] * inv,
            )
            if self.radial is None or not (x * x + y * y).max() < 4.0:
                return self.complete()[1][region]
            self.rays = x, y
        rows = window_rows(
            self.rays, self.matrix, self.radial, self.d, region, self.scale
        )
        if rows is None or len(rows) >= self.remaining:
            return self.complete()[1][region]
        projected = self[rows]
        if self.full is not None:
            return self.depth[region]
        return depth_raster(self.view, projected, self.scale)[region]


class Geometry:
    """Single-scene, read-only view data.

    Never retain a scene between calls.
    """

    def __init__(self, p, scene, *, linear_sites=False):
        self.p = p
        self.linear_sites = linear_sites
        # All poses use the same Runner conversion, at full row count.
        self.xyz = np.asarray(scene.cloud.xyz_mm, dtype=np.float64)
        self.depths = {}
        self.layers = {v.role: ImageLayer(v, p.grabcut_scale) for v in scene.views}

    def prepare(self, view):
        projection = project(self.xyz, view, cells=grid_aligned(self.p, view))
        projection.flags.writeable = False
        return projection, depth_raster(view, projection, self.p.visibility_grid_px)

    def eligibility(self, view, pixels, *, sites=None):
        """One-view depth check.

        The caller handles whole-rig risk and image checks.
        """
        p = self.p
        z = pixels[:, 2]
        if sites is None:
            if not in_frame(view, pixels, p.image_margin_px):
                return "partially_visible"
            grid = grid_coordinates(pixels, p.visibility_grid_px)
        else:
            grid = sites.coordinates(
                view, pixels, p.visibility_grid_px, p.image_margin_px
            )
        u, v, x0, x1, y0, y1 = grid
        outside = self.depths[view.role]
        # All candidate depth sites are inside this rectangle. Closing can
        # extend up to one cell and the boundary dilation another two.
        # Clip only at actual grid edges. Keep the original depth raster for
        # every scene point, including those outside the candidate.
        left, top = max(0, x0 - 3), max(0, y0 - 3)
        region = np.s_[top : y1 + 4, left : x1 + 4]
        window = (
            outside.window(region)
            if isinstance(outside, SecondaryView)
            else outside[region]
        )
        u, v = u - left, v - top
        mask = np.zeros(window.shape, np.uint8)
        if self.linear_sites:
            # One C-order cell index for occupancy and the nearest depth.
            # Both buffers are local, contiguous and shaped like the window.
            cells = v * window.shape[1] + u
            mask.ravel()[cells] = 1
        else:
            cells = (v, u)
            mask[cells] = 1
        square = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, square)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
        inside = np.full(window.shape, np.inf)
        np.minimum.at(inside.ravel() if self.linear_sites else inside, cells, z)
        interior = cv2.erode(mask, square).astype(bool)
        limit = max(
            p.minimum_occlusion_cells,
            p.interior_occlusion_fraction * np.count_nonzero(interior),
        )
        boundary = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(
            bool
        ) & ~mask.astype(bool)
        count = np.count_nonzero(boundary)
        if not count:
            return "uncertain"

        def occluded(covered):
            return (
                np.count_nonzero(interior & covered) >= limit
                or np.count_nonzero(boundary & covered) / count > p.occlusion_fraction
            )

        # At populated cells the nearest depth is known. Every missing
        # cell copies one such value and no copied depth can exceed max(z).
        # Both tests are monotone in the set of covered cells. Use the
        # original transform (including its tie rule) whenever it can matter.
        missing = ~np.isfinite(inside)
        definite = ~missing & (window < inside - p.occlusion_depth_mm)
        if occluded(definite):
            return "uncertain"
        possible = missing & (window < z.max() - p.occlusion_depth_mm)
        if not occluded(definite | possible):
            return "eligible"
        if self.linear_sites:
            # From the center of a 5x5 square, even a corner is closer
            # than every outside cell (sqrt(8) < 3). If populated, the
            # square contains *all* nearest ties. Its largest depth bounds
            # the copied value. Zero indicates an empty square, where we
            # must keep the original global bound.
            high = cv2.dilate(np.where(missing, 0.0, inside), np.ones((5, 5), np.uint8))
            possible &= (high == 0) | (window < high - p.occlusion_depth_mm)
            if not occluded(definite | possible):
                return "eligible"
        nearest = ndimage.distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        covered = (
            window < inside[tuple(cast(np.ndarray, nearest))] - p.occlusion_depth_mm
        )
        return "uncertain" if occluded(covered) else "eligible"

    def clear_footprint(self, view, pixels, visual):
        """Check a framed child next to a closer surface in the same view.

        The original boundary veto counts cells outside the child. Require strong
        point/image agreement and bound occlusion on *both* complete footprints,
        including their rims, with the smaller interior budget.
        """
        p = self.p
        scale = p.visibility_grid_px
        x, y, z = pixels.T
        u, v = (x / scale).astype(np.intp), (y / scale).astype(np.intp)
        bx, by, width, height = cv2.boundingRect(visual.view(np.uint8))
        if not width or not height:
            return False
        left, top = max(0, min(u.min(), bx) - 3), max(0, min(v.min(), by) - 3)
        region = np.s_[
            top : max(v.max() + 1, by + height) + 3,
            left : max(u.max() + 1, bx + width) + 3,
        ]
        image = visual[region]
        cells = (v - top) * image.shape[1] + u - left
        support = np.zeros(image.shape, np.uint8)
        support.ravel()[cells] = 1
        square = np.ones((3, 3), np.uint8)
        support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, square)
        contours, _ = cv2.findContours(
            support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(support, contours, -1, 1, cv2.FILLED)
        observed = support.view(bool)
        if np.count_nonzero(
            observed & image
        ) < p.image_seed_fraction * np.count_nonzero(observed | image):
            return False
        boundary = cv2.dilate(support, np.ones((5, 5), np.uint8)) > support
        if not boundary.any():
            return False
        outside = self.depths[view.role]
        window = (
            outside.window(region)
            if isinstance(outside, SecondaryView)
            else outside[region]
        )
        inside = np.full(image.shape, np.inf)
        np.minimum.at(inside.ravel(), cells, z)
        nearest = ndimage.distance_transform_edt(
            ~np.isfinite(inside), return_distances=False, return_indices=True
        )
        covered = (
            window < inside[tuple(cast(np.ndarray, nearest))] - p.occlusion_depth_mm
        )
        for mask in (observed, image):
            area = cv2.countNonZero(cv2.erode(mask.view(np.uint8), square))
            if (
                not area
                or np.count_nonzero(covered & mask)
                >= p.interior_occlusion_fraction * area
            ):
                return False
        return True


def clipped_sample(view, projection, indices, margin, *, probe=False):
    """One out-of-frame row proves clipping.

    A pass always needs the full test.
    """
    if len(indices) < 4096:
        return False
    h, w = view.image.shape[:2]
    sample = indices[:: len(indices) // 96]
    u, v, _ = (projection.image_probe(sample) if probe else projection[sample]).T
    return (
        u.min() < margin
        or u.max() >= w - margin
        or v.min() < margin
        or v.max() >= h - margin
    )


def unprepared_secondary(projection):
    return (
        isinstance(projection, SecondaryView)
        and projection.full is None
        and projection.camera is None
    )


def first_frame_area(scene, projections, parent, margin, *, probe_secondary=False):
    """Zero proves no view fully frames the rows, before the virtual risk test."""
    for view, projection in zip(scene.views, projections, strict=True):
        # Framing asks only about this child. A successful screen still
        # requires independent eligibility using the complete scene.
        probe = probe_secondary and unprepared_secondary(projection)
        if clipped_sample(view, projection, parent, margin, probe=probe):
            continue
        h, w = view.image.shape[:2]
        u, v, z = (projection.image_probe(parent) if probe else projection[parent]).T
        if (
            z.min() > 0
            and u.min() >= margin
            and v.min() >= margin
            and u.max() < w - margin
            and v.max() < h - margin
        ):
            return h * w
    return 0


class Detector(PartialPartition):
    """One detector per parent.

    A child mask may be requested more than once.
    """

    def __init__(
        self,
        parameters,
        partition,
        geometry,
        boundary=None,
        *,
        disable_full_image_grabcut=False,
        verification=None,
    ):
        super().__init__(parameters, **partition)
        if type(disable_full_image_grabcut) not in (bool,):
            raise ValueError("Expected boolean disable_full_image_grabcut")
        if verification is not None and disable_full_image_grabcut:
            raise ValueError(
                "Cannot combine foreground alternatives with the removal ablation"
            )
        self.verification = verification
        self.disable_full_image_grabcut = disable_full_image_grabcut
        self.boundary = boundary
        self.depth = geometry
        # Only partitions can request a mask and its decision more than once.
        self.images = None
        self.decisions = {}

    def image_complete(
        self,
        view,
        pixels,
        return_mask=False,
        *,
        retry_supported=None,
        separate=True,
        sites=None,
    ):
        if self.verification is not None:
            if self.images is None:
                evidence = self.verification.segment(
                    view,
                    pixels,
                    mask_required=return_mask,
                    retry_supported=retry_supported,
                    sites=sites,
                )
            else:
                key = (view.role, pixels.tobytes())
                if key not in self.images:
                    self.images[key] = self.verification.segment(
                        view, pixels, mask_required=return_mask
                    )
                evidence = self.images[key]
            if not return_mask or not evidence.positive:
                return evidence.positive
            if separate:
                return self.verification.partition_mask(view, pixels, evidence.mask)
            return evidence.mask
        # This override serves full-view eligibility and partition masks only.
        # False is the existing missing-evidence result, not a visibility veto.
        # Boundary.recheck still evaluates its original trigger and local_cut;
        # that crop calls the inherited Algorithm solver, bypassing this gate.
        if self.disable_full_image_grabcut:
            return False
        # The frozen solver reseeds before every call. Identical pixels on the
        # same view yield an identical mask for boolean and mask requests.
        if self.images is None:
            result = foreground(view, pixels, self.p, self.depth.layers[view.role])
            return result if return_mask else isinstance(result, np.ndarray)
        key = (view.role, pixels.tobytes())
        if key not in self.images:
            self.images[key] = foreground(
                view, pixels, self.p, self.depth.layers[view.role]
            )
        result = self.images[key]
        return result if return_mask else isinstance(result, np.ndarray)

    def eligibility(self, scene, indices, projections, scene_depth_cache=None):
        key = (tuple(view.role for view in scene.views), indices.tobytes())
        if key not in self.decisions:
            self.decisions[key] = self.check_views(scene, indices, projections)
        return self.decisions[key]

    def virtual_perspective_risk(self, scene, indices):
        """Screen the existing virtual border veto before image verification.

        Only the aligned pinhole case admits the direct ray bounds below. The inherited
        check keeps the distinct-cell rule, including ties, and handles every other
        calibration. No depth domain is synthesized.
        """
        check = super().virtual_perspective_risk
        margin = self.p.virtual_perspective_margin_px
        if self.verification is None or margin is None or scene.depth_view is None:
            return check(scene, indices)
        view = next(
            (
                v
                for v in scene.views
                if v.role == "color" and v.distortion_model.casefold() == "perspective"
            ),
            None,
        )
        if view is None or not len(indices):
            return check(scene, indices)
        k = np.asarray(view.intrinsics, dtype=np.float64)
        fx, fy = k[0, 0], k[1, 1]
        if (
            not np.array_equal(np.asarray(view.scene_to_camera_mm)[:3], np.eye(3, 4))
            or not np.array_equal(k[2], [0.0, 0.0, 1.0])
            or k[0, 1]
            or k[1, 0]
            or min(fx, fy) < 1
            or not np.max(np.abs(k)) <= 1e5
        ):
            return check(scene, indices)

        xyz = scene.cloud.xyz_mm.take(indices, axis=0)
        x, y, z = xyz.T
        nearest = z.min()
        if not nearest > 0 or not np.isfinite(xyz).all():
            return check(scene, indices)
        h, w = view.image.shape[:2]
        cx, cy = k[:2, 2]
        # Expand by 1e-4 pixel for arithmetic order. Positive depth makes
        # the four image-edge inequalities linear in camera coordinates.
        pad = margin + 1e-4
        left, right = (pad - cx) / fx, (w - 1 - pad - cx) / fx
        top, bottom = (pad - cy) / fy, (h - 1 - pad - cy) / fy
        if (
            left < 0 < right
            and top < 0 < bottom
            and x.min() > left * nearest
            and x.max() < right * nearest
            and y.min() > top * nearest
            and y.max() < bottom * nearest
        ):
            return False
        possible = (
            (x <= left * z) | (x >= right * z) | (y <= top * z) | (y >= bottom * z)
        )
        if np.count_nonzero(possible) < self.p.virtual_perspective_min_cells:
            return False
        border = indices[possible]
        # A subset can prove the veto. A negative sample cannot clear it.
        if len(border) > 256 and check(scene, border[:: len(border) // 128]):
            return True
        return check(scene, border)

    def check_views(self, scene, indices, projections, *, parent=False):
        if self.verification is not None:
            return self.check_images_first(scene, indices, projections, parent=parent)
        if self.virtual_perspective_risk(scene, indices):
            return "uncertain"
        framed = occluded = False
        pending = heights = None
        clear = 0
        for view, projection in zip(scene.views, projections, strict=True):
            # Both tests must pass in the same view. Check depth first so a
            # depth veto avoids the more expensive foreground segmentation.
            if clipped_sample(view, projection, indices, self.p.image_margin_px):
                continue
            pixels = (
                projection.take(indices, axis=0)
                if isinstance(projection, np.ndarray)
                else projection[indices]
            )
            decision = self.depth.eligibility(view, pixels)
            framed |= decision != "partially_visible"
            if decision != "eligible":
                occluded |= decision == "uncertain"
                continue
            if parent and self.boundary is not None:
                clear += 1
                # A floating fragment veto is only decisive on a rig with
                # exactly one depth-clear camera. A second clear view forces
                # the original solver on the pending evidence first.
                if pending is not None:
                    if self.image_complete(*pending):
                        return "eligible"
                    pending = None
                if heights is None:
                    heights = scene.cloud.xyz_mm.take(indices, axis=0) @ np.asarray(
                        scene.plane.normal
                    )
                    heights += scene.plane.offset_mm
                answer = cast(Boundary, self.boundary).decide(
                    view, pixels, heights, self.p
                )
                if answer is True:
                    return "eligible"
                if answer is False and clear == 1 and len(scene.views) > 1:
                    pending = view, pixels
                    continue
            if self.image_complete(view, pixels):
                return "eligible"
        if (
            pending is not None
            and cast(Boundary, self.boundary).recheck(*pending, self.p, occluded)
            and self.image_complete(*pending)
        ):
            return "eligible"
        return "uncertain" if framed else "partially_visible"

    def check_images_first(
        self, scene, indices, projections, *, parent=False, adjacent=False
    ):
        """Image evidence and unchanged depth eligibility must pass in one view."""
        if adjacent and parent:
            raise ValueError("Surface adjacency applies only to child verification")
        if self.virtual_perspective_risk(scene, indices):
            return "uncertain"
        framed = False
        heights = None
        p = self.p

        def parent_heights():
            nonlocal heights
            if heights is None:
                heights = scene.cloud.xyz_mm.take(indices, axis=0) @ np.asarray(
                    scene.plane.normal
                )
                heights += scene.plane.offset_mm
            return heights

        support = None

        def supported():
            nonlocal support
            if support is None:
                limit = (
                    p.elevation_mm
                    + cast(Boundary, self.boundary).minimum_floating_gap_mm
                )
                # One observed site suffices to rule out a gap. A negative
                # sample or a near tie always requires the complete test.
                if heights is None and len(indices) >= 1024:
                    rows = indices[:: len(indices) // 256]
                    sample = scene.cloud.xyz_mm.take(rows, axis=0) @ np.asarray(
                        scene.plane.normal
                    )
                    if sample.min() + scene.plane.offset_mm < limit - 1.0e-4:
                        support = True
                        return True
                support = parent_heights().min() <= limit
            return support

        guard = supported if parent else None
        positive_roles = set()
        confirmed = False
        for i, (view, projection) in enumerate(
            zip(scene.views, projections, strict=True)
        ):
            # An already framed floating parent needs two distinct images.
            # With no positives so far, the last camera cannot change that
            # outcome. Never turn clipping into uncertainty before framing.
            if (
                i == len(scene.views) - 1
                and framed
                and parent
                and support is not None
                and not support
                and not positive_roles
            ):
                return "uncertain"
            probe = unprepared_secondary(projection)
            if clipped_sample(
                view, projection, indices, p.image_margin_px, probe=probe
            ):
                continue
            if probe:
                pixels = projection.image_probe(indices)
            elif isinstance(projection, np.ndarray):
                pixels = projection.take(indices, axis=0)
            else:
                pixels = projection[indices]
            # A probe can be replaced by a full projection. Partition
            # masks have a separate cache for the same grid.
            sites = None
            if not probe and self.images is None:
                sites = FramedSites(
                    view, pixels, p.visibility_grid_px, p.image_margin_px
                )
                if sites.grid is None:
                    continue
            elif not in_frame(view, pixels, p.image_margin_px):
                continue
            framed = True
            positive = self.image_complete(
                view, pixels, retry_supported=guard, sites=sites
            )
            if not positive and parent and view.role == "color":
                near = np.count_nonzero(
                    parent_heights()
                    <= p.elevation_mm
                    + cast(Boundary, self.boundary).maximum_support_gap_mm
                )
                if near >= cast(Boundary, self.boundary).support_fraction * len(pixels):
                    positive = (
                        cast(Boundary, self.boundary).decide(view, pixels, heights, p)
                        is True
                    )
            if not positive:
                continue
            # The first camera already passed both image and scene depth.
            # A second calibrated image need only corroborate appearance.
            if confirmed and view.role not in positive_roles:
                return "eligible"
            if probe:
                # A candidate-only projection cannot establish visibility.
                # Prepare the original depth layer with the complete cloud.
                # Check evidence again if a rounding tie changes image cells.
                checked = projection[indices]
                if not np.array_equal(
                    np.floor(checked[:, :2]), np.floor(pixels[:, :2])
                ) and not self.image_complete(view, checked, retry_supported=guard):
                    continue
                pixels = checked
            if parent:
                positive_roles.add(view.role)
            depth = self.depth.eligibility(view, pixels, sites=sites)
            if depth == "uncertain" and adjacent:
                # The initial image and depth masks must agree before any
                # narrowing for separation. A parent cannot use this retry.
                visual = self.image_complete(
                    view, pixels, return_mask=True, separate=False
                )
                if isinstance(visual, np.ndarray) and self.depth.clear_footprint(
                    view, pixels, visual
                ):
                    return "eligible"
            if depth == "eligible":
                if parent and len(positive_roles) < 2 and not supported():
                    confirmed = True
                    continue
                return "eligible"
        return "uncertain" if framed else "partially_visible"

    def resolve(self, scene, parent, projections, *, unsplittable=False):
        parts = (
            None
            if unsplittable
            else children(scene.cloud.xyz_mm, scene.plane, parent, self.p)
        )
        # A partially_visible child precludes both the complete partition
        # and a mixed eligible/uncertain partition. The original virtual
        # risk check runs first and can yield uncertain even if clipped.
        if parts is not None and all(
            first_frame_area(
                scene,
                projections,
                part,
                self.p.image_margin_px,
                probe_secondary=self.verification is not None,
            )
            or self.virtual_perspective_risk(scene, part)
            for part in parts
        ):
            self.images = {}
            decisions = [self.eligibility(scene, part, projections) for part in parts]
            if self.independent(scene, parent, parts, decisions, projections):
                return [
                    CandidateResult(Segment(part), decision)
                    for part, decision in zip(parts, decisions, strict=True)
                ]
        self.images = None
        return [
            CandidateResult(
                Segment(parent),
                self.check_views(scene, parent, projections, parent=True),
            )
        ]

    def closed_child_independence(self, scene, children, decisions, projections):
        """Use the verifier's actual pixel grid for mixed-partition cross checks.

        The inherited test infers a fractional pitch from the mask shape. A padded
        raster instead has fixed integer pitch even in the final cell. Keep physical
        image bounds and count each observed cell only once.
        """
        if self.verification is None:
            return super().closed_child_independence(
                scene, children, decisions, projections
            )
        scale = self.p.visibility_grid_px
        evidence = []
        for index, decision in enumerate(decisions):
            if decision != "eligible":
                continue
            for view, projection in zip(scene.views, projections, strict=True):
                one_view = replace(scene, views=(view,))
                if (
                    self.eligibility(one_view, children[index], [projection])
                    != "eligible"
                ):
                    continue
                mask = self.image_complete(
                    view, projection[children[index]], return_mask=True
                )
                if not isinstance(mask, np.ndarray) or not mask.any():
                    continue
                h, w = view.image.shape[:2]
                checks = []
                for other, rows in enumerate(children):
                    if other == index:
                        continue
                    pixels = projection[rows]
                    x, y, z = pixels.T
                    if not np.isfinite(pixels).all() or np.any(z <= 0):
                        break
                    visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    u, v = (pixels[visible, :2] / scale).astype(np.intp).T
                    cells = np.unique(v * mask.shape[1] + u)
                    if len(cells) < self.minimum_cross_cells:
                        break
                    fraction = float(np.mean(mask.ravel()[cells]))
                    if fraction > self.maximum_cross_fraction:
                        break
                    checks.append(
                        dict(
                            other_child=other,
                            observed_unique_cells=len(cells),
                            cross_fraction=fraction,
                        )
                    )
                else:
                    evidence.append(
                        dict(
                            child=index, view_role=view.role, other_observations=checks
                        )
                    )
                    break
            else:
                return None
        return evidence

    def observed_lower_height(self, scene, rows):
        """Keep the original mixed-partition support quantile and voxel order."""
        if self.verification is None:
            return super().observed_lower_height(scene, rows)
        xyz = scene.cloud.xyz_mm.take(rows, axis=0)
        voxels = np.floor(xyz / self.p.spatial_voxel_mm).astype(np.int64)
        low = [int(column.min()) for column in voxels.T]
        # Check the subtraction and the C-order index before using fixed-width integers.
        shape = tuple(
            int(column.max()) - lo + 1 for column, lo in zip(voxels.T, low, strict=True)
        )
        volume = math.prod(shape)
        if volume > np.iinfo(np.intp).max:
            return super().observed_lower_height(scene, rows)
        voxels -= low
        keys = np.ravel_multi_index(tuple(voxels.T), shape)
        height = xyz @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
        # Direct counts for compact groups only. Each count or weight
        # array is at most 4 MiB. Both paths enumerate occupied keys in order.
        if volume <= min(4 * len(rows), 1 << 19):
            counts = np.bincount(keys)
            occupied = counts != 0
            means = np.bincount(keys, weights=height)[occupied] / counts[occupied]
        else:
            _, inverse, counts = np.unique(
                keys, return_inverse=True, return_counts=True
            )
            means = np.bincount(inverse, weights=height) / counts
        return float(
            np.quantile(
                means, cast(float, self.lower_support_quantile), method="linear"
            )
        )

    def independent(self, scene, parent, parts, decisions, projections):
        if set(decisions) == {"eligible"}:
            return self.independent_partition_foregrounds(scene, parts, projections)
        if set(decisions) != {"eligible", "uncertain"}:
            return False
        lower = self.observed_lower_height(scene, parent)
        for part, decision in zip(parts, decisions, strict=True):
            if (
                decision == "eligible"
                and self.observed_lower_height(scene, part) - lower
                > self.p.partition_radius_mm
            ):
                return False
        if self.verification is not None and self.confirm_neighbors(
            scene, parts, decisions, projections, lower
        ):
            # The list belongs to resolve(). Publish a complete partition
            # only after the whole retry succeeds. Otherwise retain all
            # original decisions for the standard mixed-partition check.
            decisions[:] = ["eligible"] * len(parts)
            return True
        return (
            self.closed_child_independence(scene, parts, decisions, projections)
            is not None
        )

    def confirm_neighbors(self, scene, parts, decisions, projections, lower):
        """A neighbor may be clear even when a nearer object borders it."""
        for part, decision in zip(parts, decisions, strict=True):
            if decision == "uncertain":
                if (
                    self.observed_lower_height(scene, part) - lower
                    > self.p.partition_radius_mm
                ):
                    return False
                if (
                    self.check_images_first(scene, part, projections, adjacent=True)
                    != "eligible"
                ):
                    return False
        return self.independent_partition_foregrounds(scene, parts, projections)


def create_components(configuration):
    if set(configuration) != {
        "a",
        "height",
        "partial_partition",
        "footprint",
        "speed",
    } or set(configuration["speed"]) - {
        "disable_full_image_grabcut",
        "verification",
    } not in ({"workers"}, {"workers", "boundary"}, {"workers", "source_order"}):
        raise ValueError("Expected complete v008 and worker settings")
    params = {k: v for k, v in configuration.items() if k != "speed"}
    original = frozen(params)
    p = original.find_candidates.__self__.p
    partition = dict(params["partial_partition"])
    speed = configuration["speed"]
    disable_full_image_grabcut = speed.get("disable_full_image_grabcut", False)
    if type(disable_full_image_grabcut) not in (bool,):
        raise ValueError("Expected boolean disable_full_image_grabcut")
    policy = Policy.parse(speed["verification"]) if "verification" in speed else None
    boundary = Boundary(**speed["boundary"]) if "boundary" in speed else None
    if policy is not None:
        if disable_full_image_grabcut:
            raise ValueError("Cannot combine verification with the removal ablation")
        if boundary is None:
            raise ValueError(
                "Foreground verification requires the parent support policy"
            )
        if (
            type(p.visibility_grid_px) not in (int,)
            or p.visibility_grid_px != p.grabcut_scale
            or not 1 <= p.visibility_grid_px <= 32
            or not 0 < p.image_seed_fraction <= 1
            or not 0 < p.interior_occlusion_fraction < 1
            or p.partition_maximum_shared_foreground >= 1
        ):
            raise ValueError(
                "Partition evidence requires aligned depth and image grids and active overlap checks"
            )
        if p.image_contrast <= 0 or not 0 < p.contrast_fraction <= 1:
            raise ValueError("Parent outlines require active contrast")
    if "source_order" in speed and speed["source_order"] is not True:
        raise ValueError("Expected true for the recorded-order control")
    source_order = boundary is not None or speed.get("source_order", False)
    workers = speed["workers"]
    if type(workers) not in (int,) or not 1 <= workers <= 4:
        raise ValueError("Expected one to four workers")
    if policy is not None and workers != 1:
        raise ValueError("Foreground alternatives require exactly one worker")
    if (
        p.proposal_mode != "spatial_components"
        or p.spatial_min_neighbors
        or p.oriented_span_filter
        or p.depth_border_margin_px > 0
        or p.metric_occlusion_fraction is not None
        or p.metric_silhouette_padding_px is not None
    ):
        raise ValueError("Unsupported geometry or visibility policy")

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def find(scene):
        if len(scene.cloud.xyz_mm) < p.minimum_points:
            return []
        # The global virtual-perspective veto is checked on the complete rig.
        # Eligibility is existential, with depth and image in the SAME view.
        # The image shortcut and its matched control use recorded order.
        views = (
            scene.views
            if source_order
            else sorted(scene.views, key=lambda v: v.image.shape[0] * v.image.shape[1])
        )
        if len({v.role for v in views}) != len(views):
            raise ValueError("Expected distinct calibrated view roles")
        scene = replace(scene, views=tuple(views))
        geometry = Geometry(p, scene, linear_sites=policy is not None)
        verification = Verifier(policy, p, boundary) if policy is not None else None

        # Overlap independent camera geometry with spatial grouping. The
        # coordinator does no foreground processing while workers are active.
        futures = []
        try:
            if pool:
                for view in views:
                    futures.append(pool.submit(geometry.prepare, view))
            unsplittable = {}
            groups, _ = spatial(
                scene.cloud.xyz_mm, scene.plane, p, p.spatial_radius_mm, unsplittable
            )
            parents = split_cores(
                original.find_candidates.__self__, scene, [idx for idx, _ in groups]
            )
            if not parents:
                return []
            if pool:
                layers = [future.result() for future in futures]
            else:
                layers = []
                for i, view in enumerate(views):
                    if i and len(geometry.xyz) >= 32768 and grid_aligned(p, view):
                        lazy = SecondaryView(geometry.xyz, view, p.visibility_grid_px)
                        layers.append((lazy, lazy))
                    else:
                        layers.append(geometry.prepare(view))
            del geometry.xyz
            projections = [pixels for pixels, _ in layers]
            geometry.depths = {
                view.role: depth for view, (_, depth) in zip(views, layers, strict=True)
            }

            def resolve(parent):
                return Detector(
                    p,
                    partition,
                    geometry,
                    boundary,
                    disable_full_image_grabcut=disable_full_image_grabcut,
                    verification=verification,
                ).resolve(
                    scene,
                    parent,
                    projections,
                    unsplittable=unsplittable.get(id(parent)) is parent,
                )

            if pool is None or len(parents) == 1:
                return [
                    candidate for parent in parents for candidate in resolve(parent)
                ]

            def cost(index):
                parent = parents[index]
                return first_frame_area(
                    scene, projections, parent, p.image_margin_px
                ), len(parent)

            # Decouple execution order from parent, child and prediction order.
            pending = {}
            for i in sorted(range(len(parents)), key=cost, reverse=True):
                pending[i] = pool.submit(resolve, parents[i])
                futures.append(pending[i])
            return [
                candidate
                for i in range(len(parents))
                for candidate in pending[i].result()
            ]
        finally:
            # Even a failed callback must finish reading the scene before returning.
            wait(futures)

    return Components(find, measurement(p, params))
