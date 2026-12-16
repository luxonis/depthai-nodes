"""Support-plane components and observed envelopes for objects of arbitrary shape."""
import math
from dataclasses import asdict, dataclass, fields, replace
from numbers import Real
from typing import Any, cast

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..callbacks import (
    CandidateResult,
    Components,
    Cuboid,
    PointCloud,
    Scene,
    Segment,
    SupportPlane,
    project_points,
)

MAX_SPATIAL_GRAPH_EDGES = 5_000_000


@dataclass(frozen=True)
class Parameters:
    visibility_mode: str = "depth_only"
    depth_border_margin_px: float = 0.0
    depth_border_min_cells: int = 12
    metric_occlusion_fraction: float | None = None
    metric_silhouette_padding_px: float | None = None
    metric_silhouette_min_cells: int = 3
    virtual_perspective_margin_px: float | None = None
    virtual_perspective_min_cells: int = 12
    grabcut_scale: int = 4
    grabcut_iterations: int = 3
    grabcut_context: float = 0.5
    image_contrast: float = 0.0
    contrast_fraction: float = 0.35
    image_seed_fraction: float = 0.0
    image_explanation_fraction: float = 0.0
    measurement_mode: str = "raw_quantile"
    footprint_opening_cells: int = 1
    outlier_voxel_mm: float = 8.0
    outlier_radius_mm: float = 24.0
    outlier_neighbor_voxels: int = 3
    edge_cell_mm: float = 8.0
    edge_band_mm: float = 8.0
    edge_window_mm: float = 35.0
    edge_quantile: float = 0.5
    minimum_edge_cells: int = 3
    flat_outline_ratio: float = 0.9
    height_band_mm: float = 12.0
    height_window_mm: float = 35.0
    height_edge_quantile: float = 0.25
    minimum_height_area_mm2: float = 100.0
    minimum_height_span_mm: float = 8.0
    minimum_height_cells: int = 3
    measurement_neighbors: int = 0
    measurement_radius_mm: float = 35.0
    refine_segments: bool = False
    recovery_conflict_policy: str = "merge"
    recovery_depth_gap_mm: float | None = None
    core_height_fraction: float = 0.0
    core_assignment: str = "elevated_only"
    partition_radius_mm: float | None = None
    partition_minimum_child_fraction: float = 0.2
    partition_minimum_seed_coverage: float = 0.9
    partition_maximum_shared_foreground: float = 0.5
    oriented_span_filter: bool = False
    spatial_voxel_mm: float = 10.0
    spatial_radius_mm: float = 24.0
    spatial_min_neighbors: int = 0
    proposal_mode: str = "plane_occupancy"
    image_grid_px: int = 4
    median_cells: int = 5
    opening_cells: int = 1
    surface_noise_mm: float = 30.0
    grid_mm: float = 5.0
    elevation_mm: float = 8.0
    maximum_height_mm: float | None = None
    closing_cells: int = 2
    minimum_points: int = 100
    minimum_cells: int = 25
    minimum_span_mm: float = 25.0
    image_margin_px: float = 10.0
    visibility_grid_px: int = 4
    occlusion_depth_mm: float = 25.0
    occlusion_fraction: float = 0.12
    interior_occlusion_fraction: float = 0.02
    minimum_occlusion_cells: int = 4
    extent_quantile: float = 0.001
    height_quantile: float = 0.995
    height_estimator: str = "quantile"
    height_patch_fraction: float = 0.2
    height_patch_max_slope: float = 0.03
    height_patch_residual_mm: float = 3.0


def plane_basis(plane: SupportPlane):
    n = np.asarray(plane.normal, dtype=float)
    seed = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(seed, n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def envelope(points, quantile=0.0):
    """Minimum-area rectangle of observed planar returns; no shape assumption."""
    if len(points) < 3:
        return None
    hull = cv2.convexHull(np.asarray(points, np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return None
    # Hull edges span all minimum-area orientations; evaluate in bounded batches.
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 7))
    best = None
    for angle in angles:
        a = np.array([np.cos(angle), np.sin(angle)])
        b = np.array([-a[1], a[0]])
        rotated = points @ np.column_stack((a, b))
        low, high = np.quantile(rotated, [quantile, 1 - quantile], axis=0)
        sides = high - low
        area = sides.prod()
        if best is None or area < best[0]:
            best = (area, a, b, low, high)
    if best is None:
        return None
    _, a, b, low, high = best
    sides = high - low
    if np.min(sides) <= 1e-6:
        return None
    center = (a * (low[0] + high[0]) + b * (low[1] + high[1])) / 2
    if sides[0] < sides[1]:
        a = b
        sides = sides[::-1]
    return center, a, sides


def supported_upper(values, band, window, quantile, minimum):
    """An observed extreme repeated across independent spatial cells."""
    values = np.sort(np.asarray(values, float))
    if len(values) < minimum:
        return None
    starts = np.searchsorted(values, values - band, side="left")
    supported = values[np.arange(1, len(values) + 1) - starts >= minimum]
    if not len(supported):
        return None
    edge = supported[-1]
    local = values[(values >= edge - window) & (values <= edge)]
    cutoff = np.quantile(local, quantile)
    observed = supported[(supported >= edge - window) & (supported <= cutoff)]
    return float(observed[-1]) if len(observed) else float(edge)


def observed_patch_height(xyz, plane, raw, parameters, fraction):
    """A supported observed plateau, or the unchanged raw height.

    Independent occupied cells carry equal weight. No missing cells are filled. Higher
    supported cell geometry vetoes the plateau interpretation.
    """
    if raw is None:
        return None
    u, v, n = plane_basis(plane)
    xy = xyz @ np.column_stack((u, v))
    height = xyz @ n + plane.offset_mm
    _, inverse, counts = np.unique(
        np.floor(xy / parameters["grid_mm"]).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    keep = counts[inverse] >= 2
    if np.count_nonzero(keep) < 3:
        return raw
    xy = xy[keep]
    height = height[keep]
    cells, inverse = np.unique(
        np.floor(xy / parameters["edge_cell_mm"]).astype(np.int64),
        axis=0,
        return_inverse=True,
    )
    cells -= cells.min(axis=0)
    shape = cells.max(axis=0) + 1
    if shape.prod() > 25_000_000:
        return raw
    full_count = np.bincount(inverse)
    full_mean = np.bincount(inverse, weights=height) / full_count
    upper = (height >= raw - parameters["height_window_mm"]) & (
        height <= raw + parameters["height_band_mm"]
    )
    count = np.bincount(inverse[upper], minlength=len(cells))
    valid = count > 0
    if np.count_nonzero(valid) < parameters["minimum_height_cells"]:
        return raw
    mean = np.bincount(
        inverse[upper], weights=height[upper], minlength=len(cells)
    ) / np.maximum(count, 1)
    values = mean[valid]
    edges = np.arange(
        np.floor(values.min() / 2) * 2, np.ceil(values.max() / 2) * 2 + 4, 2.0
    )
    bins, _ = np.histogram(values, edges)
    support = np.convolve(bins, np.ones(5, dtype=int), mode="same")
    # np.convolve('same') is wider for fewer than five bins.
    if len(bins) < 5:
        support = np.convolve(bins, np.ones(5, dtype=int), mode="full")[
            2 : 2 + len(bins)
        ]
    peak = int(np.flatnonzero(support == support.max())[-1])
    center = (edges[peak] + edges[peak + 1]) / 2
    selected = valid & (np.abs(mean - center) <= 5.0)
    mask = np.zeros(tuple(shape[::-1]), np.uint8)
    c = cells[selected]
    mask[c[:, 1], c[:, 0]] = 1
    count_components, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, cast(Any, 8)
    )
    if count_components < 2:
        return raw
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    patch = (labels == component).astype(np.uint8)
    if stats[component, cv2.CC_STAT_AREA] < fraction * len(cells):
        return raw
    patch = np.pad(patch, 2)
    if (
        np.count_nonzero(cv2.erode(patch, np.ones((3, 3), np.uint8)))
        * parameters["edge_cell_mm"] ** 2
        < parameters["minimum_height_area_mm2"]
    ):
        return raw
    chosen = selected & (labels[cells[:, 1], cells[:, 0]] == component)
    patch_xy = cells[chosen].astype(float) * parameters["edge_cell_mm"]
    patch_xy -= patch_xy.mean(axis=0)
    patch_h = mean[chosen] - mean[chosen].mean()
    slope = np.linalg.lstsq(patch_xy, patch_h, rcond=None)[0]
    residual = patch_h - patch_xy @ slope
    if np.linalg.norm(slope) > parameters.get(
        "height_patch_max_slope", 0.03
    ) or np.quantile(np.abs(residual), 0.9) > parameters.get(
        "height_patch_residual_mm", 3.0
    ):
        return raw
    estimate = float(np.median(mean[chosen]))
    # Multiple observed layers must not dilute a real upper surface into the
    # lower cell mean. An actually occupied higher 2D patch vetoes the plateau,
    # even when each upper cell has only one observed return.
    upper_count = np.bincount(
        inverse[height > estimate + parameters["height_band_mm"]], minlength=len(cells)
    )
    higher = (full_mean > estimate + parameters["height_band_mm"]) | (upper_count > 0)
    high_mask = np.zeros(tuple(shape[::-1]), np.uint8)
    c = cells[higher]
    high_mask[c[:, 1], c[:, 0]] = 1
    if (
        np.count_nonzero(cv2.erode(np.pad(high_mask, 2), np.ones((3, 3), np.uint8)))
        * parameters["edge_cell_mm"] ** 2
        >= parameters["minimum_height_area_mm2"]
    ):
        return raw
    return estimate


class Algorithm:
    def __init__(self, parameters):
        if (
            parameters.refine_segments
            or parameters.recovery_conflict_policy != "merge"
            or parameters.recovery_depth_gap_mm is not None
        ):
            raise ValueError(
                "Geometry recovery was withdrawn; use its pinned historical source for reproduction"
            )
        self.p = parameters

    def image_proposals(self, scene):
        p = self.p
        view = next(v for v in scene.views if v.role == "color")
        projected = project_points(scene.cloud.xyz_mm, view)
        height = (
            scene.cloud.xyz_mm @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
        )
        scale = p.image_grid_px
        h, w = view.image.shape[:2]
        shape = ((h + scale - 1) // scale, (w + scale - 1) // scale)
        good = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 0)
        coords = np.zeros((len(projected), 2), dtype=int)
        coords[good] = np.floor(projected[good, :2] / scale).astype(int)
        good &= (
            (coords[:, 0] >= 0)
            & (coords[:, 0] < shape[1])
            & (coords[:, 1] >= 0)
            & (coords[:, 1] < shape[0])
        )
        indices = np.flatnonzero(good)
        c = coords[indices]
        flat = c[:, 1] * shape[1] + c[:, 0]
        count = np.bincount(flat, minlength=np.prod(shape)).reshape(shape)
        sums = np.bincount(
            flat, weights=height[indices], minlength=np.prod(shape)
        ).reshape(shape)
        mean = sums / np.maximum(count, 1)
        missing = count == 0
        distance, nearest = ndimage.distance_transform_edt(missing, return_indices=True)
        filled = mean[tuple(cast(np.ndarray, nearest))]
        smoothed = ndimage.median_filter(filled, size=p.median_cells)
        mask = (
            (smoothed > p.elevation_mm)
            & (
                (smoothed < p.maximum_height_mm)
                if p.maximum_height_mm is not None
                else np.ones_like(smoothed, dtype=bool)
            )
            & (distance < 3)
        ).astype(np.uint8)
        if p.opening_cells:
            r = p.opening_cells
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, np.ones((2 * r + 1, 2 * r + 1), np.uint8)
            )
        if p.closing_cells:
            r = p.closing_cells
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8)
            )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, cast(Any, 8))
        membership = labels[c[:, 1], c[:, 0]]
        # Drop depth outliers relative to their observed local surface, with a
        # symmetric tolerance; no replacement dimensions or hidden surfaces.
        residual = np.abs(height[indices] - smoothed[c[:, 1], c[:, 0]])
        selected = (
            (membership > 0)
            & (height[indices] > p.elevation_mm / 4)
            & (residual <= p.surface_noise_mm)
        )
        order = np.flatnonzero(selected)
        order = order[np.argsort(membership[order], kind="stable")]
        if not len(order):
            return []
        groups = np.split(order, np.flatnonzero(np.diff(membership[order])) + 1)
        return [
            indices[g].astype(np.int32)
            for g in groups
            if len(g) >= p.minimum_points
            and stats[cast(int, membership[g[0]]), cv2.CC_STAT_AREA] >= p.minimum_cells
        ]

    def spatial_proposals(self, scene):
        """Connected observed 3D surfaces; height-disjoint returns stay separate."""
        p = self.p
        xyz = scene.cloud.xyz_mm
        heights = xyz @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
        keep = heights > p.elevation_mm
        if p.maximum_height_mm is not None:
            keep &= heights < p.maximum_height_mm
        rows = np.flatnonzero(keep)
        if not len(rows):
            return []
        points = xyz[rows]
        voxels, inverse, counts = np.unique(
            np.floor(points / p.spatial_voxel_mm).astype(np.int64),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        centroids = np.column_stack(
            [
                np.bincount(inverse, weights=coordinate) / counts
                for coordinate in points.T
            ]
        )
        supported = (
            cKDTree(centroids).query_ball_point(
                centroids, p.spatial_radius_mm, return_length=True
            )
            - 1
            >= p.spatial_min_neighbors
            if p.spatial_min_neighbors
            else np.ones(len(centroids), bool)
        )
        active = np.flatnonzero(supported)
        if not len(active):
            return []
        active_tree = cKDTree(centroids[active])
        edge_count = (
            int(active_tree.count_neighbors(active_tree, p.spatial_radius_mm))
            - len(active)
        ) // 2
        if edge_count > MAX_SPATIAL_GRAPH_EDGES:
            raise ValueError("Spatial neighborhood exceeds workspace edge limit")
        pairs = active_tree.query_pairs(p.spatial_radius_mm, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])),
            shape=(len(active), len(active)),
        ).tocsr()
        _, groups = connected_components(graph, directed=False)
        membership = np.full(len(centroids), -1, np.int32)
        membership[active] = groups
        point_groups = membership[inverse]
        selected = np.flatnonzero(point_groups >= 0)
        if not len(selected):
            return []
        order = selected[np.argsort(point_groups[selected], kind="stable")]
        components = np.split(order, np.flatnonzero(np.diff(point_groups[order])) + 1)
        voxel_counts = np.bincount(groups)
        u, v, _ = plane_basis(scene.plane)
        basis = np.column_stack((u, v))
        return [
            rows[g].astype(np.int32)
            for g in components
            if len(g) >= p.minimum_points
            and voxel_counts[point_groups[g[0]]] >= p.minimum_cells
            and np.min(np.ptp(points[g] @ basis, axis=0)) >= p.minimum_span_mm
        ]

    def proposals(self, scene):
        if self.p.proposal_mode == "spatial_components":
            return self.spatial_proposals(scene)
        if self.p.proposal_mode == "image_height":
            return self.image_proposals(scene)
        p = self.p
        xyz = scene.cloud.xyz_mm
        u, v, n = plane_basis(scene.plane)
        height = xyz @ n + scene.plane.offset_mm
        indices = np.flatnonzero(
            (height > p.elevation_mm)
            & (
                (height < p.maximum_height_mm)
                if p.maximum_height_mm is not None
                else np.ones_like(height, dtype=bool)
            )
        )
        if not len(indices):
            return []
        xy = xyz[indices] @ np.column_stack((u, v))
        cells = np.floor(xy / p.grid_mm).astype(np.int64)
        origin = cells.min(axis=0)
        cells -= origin
        shape = cells.max(axis=0) + 1
        # Reject unbounded workspace allocation rather than corrupting the process.
        if shape.prod() > 25_000_000:
            raise ValueError("Support-plane occupancy exceeds workspace limit")
        mask = np.zeros(tuple(shape[::-1]), np.uint8)
        mask[cells[:, 1], cells[:, 0]] = 1
        r = p.closing_cells
        connected = (
            cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8)
            )
            if r
            else mask
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(connected, cast(Any, 8))
        membership = labels[cells[:, 1], cells[:, 0]]
        order = np.argsort(membership, kind="stable")
        splits = np.flatnonzero(np.diff(membership[order])) + 1
        candidates = []
        for group in np.split(order, splits):
            label = membership[group[0]]
            if (
                label == 0
                or len(group) < p.minimum_points
                or stats[cast(int, label), cv2.CC_STAT_AREA] < p.minimum_cells
            ):
                continue
            if np.min(np.ptp(xy[group], axis=0)) < p.minimum_span_mm:
                continue
            candidates.append(indices[group].astype(np.int32))
        return candidates

    def split_cores(self, scene, proposals):
        p = self.p
        if p.core_height_fraction <= 0:
            return proposals
        u, v, n = plane_basis(scene.plane)
        out = []
        for indices in proposals:
            xyz = scene.cloud.xyz_mm[indices]
            height = xyz @ n + scene.plane.offset_mm
            threshold = max(
                p.elevation_mm, float(np.quantile(height, 0.9)) * p.core_height_fraction
            )
            keep = np.flatnonzero(height > threshold)
            if len(keep) < 2 * p.minimum_points:
                out.append(indices)
                continue
            xy = xyz[keep] @ np.column_stack((u, v))
            cells = np.floor(xy / p.grid_mm).astype(np.int64)
            cells -= cells.min(axis=0)
            shape = cells.max(axis=0) + 1
            if shape.prod() > 25_000_000:
                out.append(indices)
                continue
            mask = np.zeros(tuple(shape[::-1]), np.uint8)
            mask[cells[:, 1], cells[:, 0]] = 1
            radius = p.closing_cells
            if radius:
                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_CLOSE,
                    np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
                )
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, cast(Any, 8))
            membership = labels[cells[:, 1], cells[:, 0]]
            order = np.argsort(membership, kind="stable")
            groups = np.split(order, np.flatnonzero(np.diff(membership[order])) + 1)
            core_local = [
                keep[g]
                for g in groups
                if membership[g[0]] > 0
                and len(g) >= p.minimum_points
                and stats[cast(int, membership[g[0]]), cv2.CC_STAT_AREA]
                >= p.minimum_cells
            ]
            if len(core_local) < 2:
                out.append(indices)
                continue
            if p.core_assignment == "elevated_only":
                out.extend(indices[g] for g in core_local)
                continue
            # The cores identify separate observed surfaces. Assign the remaining
            # original component rows to their nearest observed core, retaining
            # lower sides/base geometry instead of measuring only the upper seed.
            seed_rows = np.concatenate(core_local)
            seed_group = np.concatenate(
                [np.full(len(g), i, np.int32) for i, g in enumerate(core_local)]
            )
            voxels, inverse, counts = np.unique(
                np.column_stack(
                    (
                        seed_group,
                        np.floor(xyz[seed_rows] / p.spatial_voxel_mm).astype(np.int64),
                    )
                ),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            centers = np.column_stack(
                [
                    np.bincount(inverse, weights=coordinate) / counts
                    for coordinate in xyz[seed_rows].T
                ]
            )
            coordinates = xyz
            if p.core_assignment == "nearest_planar":
                centers = centers @ np.column_stack((u, v))
                coordinates = xyz @ np.column_stack((u, v))
            _, nearest = cKDTree(centers).query(coordinates)
            assigned = voxels[nearest, 0].astype(np.int32)
            assigned[seed_rows] = seed_group
            out.extend(indices[assigned == i] for i in range(len(core_local)))
        return out

    def independent_partition_foregrounds(self, scene, children, projections):
        """Require each pair to have distinct recovered foreground evidence."""
        p = self.p
        if p.partition_maximum_shared_foreground >= 1:
            return True
        unresolved = {
            (i, j) for i in range(len(children)) for j in range(i + 1, len(children))
        }
        for view, projected in zip(scene.views, projections):
            masks = {}
            h, w = view.image.shape[:2]
            for i in {index for pair in unresolved for index in pair}:
                pixels = projected[children[i]]
                if not np.all(np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0)):
                    continue
                if np.any(pixels[:, :2].min(axis=0) < p.image_margin_px) or np.any(
                    pixels[:, :2].max(axis=0)
                    >= [w - p.image_margin_px, h - p.image_margin_px]
                ):
                    continue
                foreground = self.image_complete(view, pixels, return_mask=True)
                if isinstance(foreground, np.ndarray) and foreground.any():
                    masks[i] = foreground
            for i, j in list(unresolved):
                if i not in masks or j not in masks:
                    continue
                smaller = min(np.count_nonzero(masks[i]), np.count_nonzero(masks[j]))
                overlap = np.count_nonzero(masks[i] & masks[j]) / smaller
                if overlap <= p.partition_maximum_shared_foreground:
                    unresolved.remove((i, j))
            if not unresolved:
                return True
        return False

    def partition_proposals(self, scene, parents, projections, scene_depth_cache):
        """Conditionally partition a parent, conserving every original row.

        Narrower observed cores propose the partition. All significant children must
        independently pass eligibility and recovered-foreground separation; otherwise
        the original parent is retained. Measurement is never called.
        """
        p = self.p
        if p.partition_radius_mm is None:
            return parents
        fine = Algorithm(
            replace(
                p, spatial_radius_mm=p.partition_radius_mm, partition_radius_mm=None
            )
        )
        result = []
        for parent in parents:
            xyz = scene.cloud.xyz_mm[parent]
            local = replace(scene, cloud=PointCloud(xyz, scene.cloud.frame))
            seeds = fine.spatial_proposals(local)
            parent_voxels = len(
                np.unique(np.floor(xyz / p.spatial_voxel_mm).astype(np.int64), axis=0)
            )
            seeds = [
                rows
                for rows in seeds
                if len(
                    np.unique(
                        np.floor(xyz[rows] / p.spatial_voxel_mm).astype(np.int64),
                        axis=0,
                    )
                )
                >= p.partition_minimum_child_fraction * parent_voxels
            ]
            if len(seeds) < 2 or sum(
                map(len, seeds)
            ) < p.partition_minimum_seed_coverage * len(parent):
                result.append(parent)
                continue
            seed_rows = np.concatenate(seeds)
            seed_groups = np.concatenate(
                [np.full(len(rows), i, np.int32) for i, rows in enumerate(seeds)]
            )
            voxels, inverse, counts = np.unique(
                np.column_stack(
                    (
                        seed_groups,
                        np.floor(xyz[seed_rows] / p.spatial_voxel_mm).astype(np.int64),
                    )
                ),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            centers = np.column_stack(
                [np.bincount(inverse, weights=c) / counts for c in xyz[seed_rows].T]
            )
            _, nearest = cKDTree(centers).query(xyz)
            assignment = voxels[nearest, 0].astype(np.int32)
            assignment[seed_rows] = seed_groups
            children = [parent[assignment == i] for i in range(len(seeds))]
            eligible = all(
                self.eligibility(scene, rows, projections, scene_depth_cache)
                == "eligible"
                for rows in children
            )
            if eligible and self.independent_partition_foregrounds(
                scene, children, projections
            ):
                result.extend(children)
            else:
                result.append(parent)
        return result

    def image_complete(self, view, pixels, return_mask=False):
        p = self.p
        scale = p.grabcut_scale
        h, w = view.image.shape[:2]
        shape = (max(1, h // scale), max(1, w // scale))
        image = cv2.resize(view.image, shape[::-1], interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        # A uniform image has zero foreground/background Lab contrast for every
        # possible mask. Avoid a degenerate, expensive GrabCut max-flow solve.
        if (
            p.image_contrast > 0
            and p.contrast_fraction > 0
            and np.all(image == image[0, 0])
        ):
            return False
        coords = np.floor(pixels[:, :2] / [w / shape[1], h / shape[0]]).astype(int)
        coords = np.clip(coords, [0, 0], np.array(shape[::-1]) - 1)
        seeds = np.zeros(shape, np.uint8)
        seeds[coords[:, 1], coords[:, 0]] = 1
        seeds = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(seeds, contours, -1, 1, cv2.FILLED)
        low = coords.min(axis=0)
        high = coords.max(axis=0)
        margin = np.maximum(np.ceil((high - low) * p.grabcut_context).astype(int), 16)
        lo = np.maximum(low - margin, 0)
        hi = np.minimum(high + margin, np.array(shape[::-1]) - 1)
        mask = np.full(shape, cv2.GC_BGD, np.uint8)
        mask[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1] = cv2.GC_PR_BGD
        mask[seeds > 0] = cv2.GC_PR_FGD
        sure = cv2.erode(seeds, np.ones((5, 5), np.uint8)) > 0
        if np.count_nonzero(sure) < 5:
            return False
        mask[sure] = cv2.GC_FGD
        if not np.any(mask == cv2.GC_BGD):
            distance = cast(
                np.ndarray, ndimage.distance_transform_edt(~(seeds.astype(bool)))
            )
            mask[distance > max(5, float(distance.max()) * 0.9)] = cv2.GC_BGD
        if not np.any(mask == cv2.GC_BGD):
            return False
        cv2.setRNGSeed(0)
        cv2.grabCut(
            image,
            mask,
            cast(Any, None),
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            p.grabcut_iterations,
            cv2.GC_INIT_WITH_MASK,
        )
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
        _, cc = cv2.connectedComponents(fg, cast(Any, 8))
        ids = np.unique(cc[sure])
        ids = ids[ids > 0]
        fg = np.isin(cc, ids)
        if p.image_seed_fraction:
            # Evaluate actual projected support, not contour-filled seed area.
            observed = np.unique(coords, axis=0)
            if np.mean(fg[observed[:, 1], observed[:, 0]]) < p.image_seed_fraction:
                return False
        if p.image_contrast > 0:
            inner = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(
                bool
            )
            outer = ~cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(
                bool
            )
            boundary = (
                cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                & ~fg
            )
            if not inner.any() or not outer.any() or not boundary.any():
                return False
            ni = ndimage.distance_transform_edt(
                ~inner, return_distances=False, return_indices=True
            )
            no = ndimage.distance_transform_edt(
                ~outer, return_distances=False, return_indices=True
            )
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
            delta = np.linalg.norm(lab[tuple(ni)] - lab[tuple(no)], axis=2)
            if np.mean(delta[boundary] >= p.image_contrast) < p.contrast_fraction:
                return False
        border = max(1, int(np.ceil(p.image_margin_px / scale)))
        # A foreground region that reaches a forced ROI edge lacks evidence of
        # a closed silhouette, even when that edge is inside the image.
        if (
            (fg[max(0, lo[1] - 1) : lo[1] + 2].any() and lo[1] > 0)
            or (fg[hi[1] - 1 : hi[1] + 2].any() and hi[1] < shape[0] - 1)
            or (fg[:, max(0, lo[0] - 1) : lo[0] + 2].any() and lo[0] > 0)
            or (fg[:, hi[0] - 1 : hi[0] + 2].any() and hi[0] < shape[1] - 1)
        ):
            return False
        complete = not (
            fg[:border].any()
            or fg[-border:].any()
            or fg[:, :border].any()
            or fg[:, -border:].any()
        )
        if complete and p.image_explanation_fraction:
            explained = cv2.dilate(seeds, np.ones((3, 3), np.uint8)).astype(bool)
            area = np.count_nonzero(fg)
            if (
                not area
                or np.count_nonzero(fg & explained) / area
                < p.image_explanation_fraction
            ):
                return False
        return fg if complete and return_mask else complete

    def full_scene_depth(self, view, projected):
        scale = self.p.visibility_grid_px
        h, w = view.image.shape[:2]
        shape = ((h + scale - 1) // scale, (w + scale - 1) // scale)
        good = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 0)
        coords = np.zeros((len(projected), 2), dtype=int)
        coords[good] = np.floor(projected[good, :2] / scale).astype(int)
        good &= (
            (coords[:, 0] >= 0)
            & (coords[:, 0] < shape[1])
            & (coords[:, 1] >= 0)
            & (coords[:, 1] < shape[0])
        )
        depth = np.full(shape, np.inf)
        c = coords[good]
        np.minimum.at(depth, (c[:, 1], c[:, 0]), projected[good, 2])
        depth.flags.writeable = False
        return depth

    def depth_frame_risk(self, scene, indices):
        """An optional calibrated safety band, not a validity/completeness test.

        Count independent observed depth-grid cells. Interior missing depth is not
        examined, and legacy scenes without a declared domain are unchanged.
        """
        p = self.p
        if p.depth_border_margin_px <= 0 or scene.depth_view is None:
            return False
        view = scene.depth_view
        pixels = project_points(scene.cloud.xyz_mm[indices], view)
        if not np.all(np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0)):
            return True
        distance = np.minimum.reduce(
            (
                pixels[:, 0],
                pixels[:, 1],
                view.width - 1 - pixels[:, 0],
                view.height - 1 - pixels[:, 1],
            )
        )
        near = pixels[distance <= p.depth_border_margin_px, :2]
        if not len(near):
            return False
        # Integer-valued float cells avoid overflow for finite off-frame rays.
        cells = np.unique(np.floor(near), axis=0)
        return len(cells) >= p.depth_border_min_cells

    def virtual_perspective_risk(self, scene, indices):
        """An assumed ideal Perspective canvas, not the SDK/cloud boundary.

        Keep the delivered color K, dimensions and pose, remove distortion only for this
        internal risk projection. Never replace Scene.depth_view with this proxy. Actual
        producer output transformation is still required to establish the real cloud
        domain. Missing interior depth is not examined.
        """
        p = self.p
        if p.virtual_perspective_margin_px is None or scene.depth_view is None:
            return False
        view = next(
            (
                view
                for view in scene.views
                if view.role == "color"
                and view.distortion_model.casefold() == "perspective"
            ),
            None,
        )
        if view is None:
            return False
        virtual = replace(view, distortion_coefficients=())
        pixels = project_points(scene.cloud.xyz_mm[indices], virtual)
        valid = np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0)
        pixels = pixels[valid]
        if not len(pixels):
            return False
        h, w = view.image.shape[:2]
        distance = np.minimum.reduce(
            (pixels[:, 0], pixels[:, 1], w - 1 - pixels[:, 0], h - 1 - pixels[:, 1])
        )
        cells = np.unique(
            np.floor(pixels[distance <= p.virtual_perspective_margin_px, :2]), axis=0
        )
        return len(cells) >= p.virtual_perspective_min_cells

    def metric_occlusion_risk(self, scene, indices, cache):
        """Use actual nearer returns in the declared depth domain as a veto.

        The filled raster silhouette and nearest observed depth are approximate. Missing
        depth alone never counts as an occluder. Off-domain points are excluded here;
        this is not a frame-completeness test.
        """
        p = self.p
        domain = scene.depth_view
        if p.metric_occlusion_fraction is None or domain is None:
            return False
        key = ("metric-domain-depth", p.visibility_grid_px)
        scale = p.visibility_grid_px
        shape = (
            (domain.height + scale - 1) // scale,
            (domain.width + scale - 1) // scale,
        )
        if key not in cache:
            projected = project_points(scene.cloud.xyz_mm, domain)
            valid = np.isfinite(projected).all(axis=1) & (projected[:, 2] > 0)
            valid &= (projected[:, 0] >= 0) & (projected[:, 0] < domain.width)
            valid &= (projected[:, 1] >= 0) & (projected[:, 1] < domain.height)
            coords = np.zeros((len(projected), 2), dtype=np.int64)
            coords[valid] = np.floor(projected[valid, :2] / scale).astype(np.int64)
            depth = np.full(shape, np.inf)
            np.minimum.at(
                depth, (coords[valid, 1], coords[valid, 0]), projected[valid, 2]
            )
            cache[key] = (projected, valid, coords, depth)
        projected, valid, all_coords, outside_depth = cache[key]
        rows = indices[valid[indices]]
        if not len(rows):
            return False
        coords = all_coords[rows]
        mask = np.zeros(shape, np.uint8)
        mask[coords[:, 1], coords[:, 0]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
        depth = np.full(shape, np.inf)
        np.minimum.at(depth, (coords[:, 1], coords[:, 0]), projected[rows, 2])
        nearest = ndimage.distance_transform_edt(
            ~np.isfinite(depth), return_distances=False, return_indices=True
        )
        expected = depth[tuple(cast(np.ndarray, nearest))]
        boundary = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(
            bool
        ) & ~mask.astype(bool)
        count = np.count_nonzero(boundary)
        nearer = np.count_nonzero(
            boundary & (outside_depth < expected - p.occlusion_depth_mm)
        )
        return bool(
            count
            and nearer >= p.minimum_occlusion_cells
            and nearer / count > p.metric_occlusion_fraction
        )

    def metric_silhouette_safe(self, view, pixels, foreground, domain):
        """Approximate risk from observed image boundary and depth interval.

        Both observed camera-depth endpoints must map a boundary cell outside the same
        calibrated depth edge. This does not reconstruct missing parts or establish that
        all intermediate rays or surfaces are complete.
        """
        p = self.p
        if p.metric_silhouette_padding_px is None or domain is None:
            return True
        fh, fw = foreground.shape
        h, w = view.image.shape[:2]
        mask = foreground.astype(np.uint8)
        yy, xx = np.nonzero(mask - cv2.erode(mask, np.ones((3, 3), np.uint8)))
        if not len(xx):
            return False
        image_pixels = np.column_stack(
            ((xx + 0.5) * w / fw - 0.5, (yy + 0.5) * h / fh - 0.5)
        )
        homogeneous = (
            np.column_stack((image_pixels, np.ones(len(xx))))
            @ np.linalg.inv(np.asarray(view.intrinsics)).T
        )
        normalized = homogeneous[:, :2] / homogeneous[:, 2:]
        distortion = np.asarray(view.distortion_coefficients)
        model = view.distortion_model.casefold()
        if model == "perspective" and len(distortion):
            normalized = cv2.undistortPointsIter(
                normalized.reshape(-1, 1, 2),
                np.eye(3),
                distortion,
                cast(Any, None),
                cast(Any, None),
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10),
            ).reshape(-1, 2)
        elif model == "fisheye":
            normalized = cv2.fisheye.undistortPoints(
                normalized.reshape(-1, 1, 2), np.eye(3), distortion
            ).reshape(-1, 2)
        elif model not in {"perspective", "none"}:
            return False
        rays = np.column_stack((normalized, np.ones(len(xx))))
        scene_from_source = np.linalg.inv(np.asarray(view.scene_to_camera_mm))
        bounds = []
        for z in [pixels[:, 2].min(), pixels[:, 2].max()]:
            source = rays * z
            xyz = source @ scene_from_source[:3, :3].T + scene_from_source[:3, 3]
            bounds.append(project_points(xyz, domain))
        bounds = np.asarray(bounds)
        if not np.all(np.isfinite(bounds)) or np.any(bounds[:, :, 2] <= 0):
            return False
        padding = p.metric_silhouette_padding_px
        outside = np.stack(
            (
                bounds[:, :, 0] < -padding,
                bounds[:, :, 1] < -padding,
                bounds[:, :, 0] >= domain.width + padding,
                bounds[:, :, 1] >= domain.height + padding,
            ),
            axis=-1,
        )
        risk = np.any(np.all(outside, axis=0), axis=-1)
        return np.count_nonzero(risk) < p.metric_silhouette_min_cells

    def eligibility(self, scene, indices, projections, scene_depth_cache=None):
        cache = {} if scene_depth_cache is None else scene_depth_cache
        if (
            self.depth_frame_risk(scene, indices)
            or self.virtual_perspective_risk(scene, indices)
            or self.metric_occlusion_risk(scene, indices, cache)
        ):
            return "uncertain"
        p = self.p
        fully_framed = False
        for view_index, (view, projected) in enumerate(zip(scene.views, projections)):
            pixels = projected[indices]
            h, w = view.image.shape[:2]
            good = np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0)
            if not np.all(good):
                continue
            low, high = pixels[:, :2].min(axis=0), pixels[:, :2].max(axis=0)
            if np.any(low < p.image_margin_px) or np.any(
                high >= [w - p.image_margin_px, h - p.image_margin_px]
            ):
                continue
            fully_framed = True
            if p.visibility_mode == "grabcut":
                if p.metric_silhouette_padding_px is None or scene.depth_view is None:
                    if not self.image_complete(view, pixels):
                        continue
                else:
                    foreground = self.image_complete(view, pixels, return_mask=True)
                    if not isinstance(
                        foreground, np.ndarray
                    ) or not self.metric_silhouette_safe(
                        view, pixels, foreground, scene.depth_view
                    ):
                        continue
            scale = p.visibility_grid_px
            grid_shape = ((h + scale - 1) // scale, (w + scale - 1) // scale)
            coords = np.floor(pixels[:, :2] / scale).astype(int)
            mask = np.zeros(grid_shape, np.uint8)
            mask[coords[:, 1], coords[:, 0]] = 1
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
            boundary = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(
                bool
            ) & ~mask.astype(bool)
            inside_depth = np.full(grid_shape, np.inf)
            np.minimum.at(inside_depth, (coords[:, 1], coords[:, 0]), pixels[:, 2])
            valid_depth = np.isfinite(inside_depth)
            nearest = ndimage.distance_transform_edt(
                ~valid_depth, return_distances=False, return_indices=True
            )
            expected = inside_depth[tuple(cast(np.ndarray, nearest))]
            if scene_depth_cache is None:
                outside_depth = self.full_scene_depth(view, projected)
            else:
                key = (view_index, grid_shape, p.visibility_grid_px)
                if key not in scene_depth_cache:
                    scene_depth_cache[key] = self.full_scene_depth(view, projected)
                outside_depth = scene_depth_cache[key]
            interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
            covered = outside_depth < expected - p.occlusion_depth_mm
            intrusions = interior & covered
            limit = max(
                p.minimum_occlusion_cells,
                p.interior_occlusion_fraction * np.count_nonzero(interior),
            )
            if np.count_nonzero(intrusions) >= limit:
                continue
            count = np.count_nonzero(boundary)
            nearer = boundary & (outside_depth < expected - p.occlusion_depth_mm)
            if count and np.count_nonzero(nearer) / count <= p.occlusion_fraction:
                return "eligible"
        return "uncertain" if fully_framed else "partially_visible"

    def find_candidates(self, scene: Scene):
        proposals = self.split_cores(scene, self.proposals(scene))
        if not proposals:
            return []
        projections = [project_points(scene.cloud.xyz_mm, view) for view in scene.views]
        # This cache belongs to one callback, never to the Algorithm instance.
        # Candidate masks and expected/interior depths remain candidate-specific.
        scene_depth_cache = {}
        proposals = self.partition_proposals(
            scene, proposals, projections, scene_depth_cache
        )
        results = []
        basis = (
            np.column_stack(plane_basis(scene.plane)[:2])
            if self.p.oriented_span_filter
            else None
        )
        for indices in proposals:
            if basis is not None:
                outline = envelope(scene.cloud.xyz_mm[indices] @ basis, 0.0)
                if outline is None or min(outline[2]) < self.p.minimum_span_mm:
                    results.append(CandidateResult(Segment(indices), "background"))
                    continue
            results.append(
                CandidateResult(
                    Segment(indices),
                    self.eligibility(scene, indices, projections, scene_depth_cache),
                )
            )
        return results

    def height_with_evidence(self, xy, heights, estimate):
        """Keep height unknown when the upper returns lack a usable 2D patch.

        A vertical strip ending in the cloud does not establish an observed top. This
        conservative support test never completes a missing upper surface.
        """
        p = self.p
        if estimate is None or not np.isfinite(estimate) or estimate <= 0:
            return None
        top = xy[heights >= estimate - p.height_band_mm]
        if len(top) < 3:
            return None
        cells = np.floor(top / p.edge_cell_mm).astype(np.int64)
        cells -= cells.min(axis=0)
        shape = cells.max(axis=0) + 1
        if shape.prod() > 25_000_000:
            return None
        occupied = np.zeros(tuple(shape[::-1]), np.uint8)
        occupied[cells[:, 1], cells[:, 0]] = 1
        occupied = np.pad(occupied, 2)
        # Missing cells are missing evidence; never bridge them into a top.
        interior = cv2.erode(occupied, np.ones((3, 3), np.uint8))
        if np.count_nonzero(interior) * p.edge_cell_mm**2 < p.minimum_height_area_mm2:
            return None
        outline = envelope(top, 0)
        if outline is None or np.min(outline[2]) < p.minimum_height_span_mm:
            return None
        return float(estimate)

    def supported_measure(self, parcel, plane):
        p = self.p
        xyz = parcel.xyz_mm
        if len(xyz) < 3:
            return None
        cells = np.floor(xyz / p.outlier_voxel_mm).astype(np.int64)
        unique, inverse, counts = np.unique(
            cells, axis=0, return_inverse=True, return_counts=True
        )
        centroids = np.column_stack(
            [np.bincount(inverse, weights=coordinate) / counts for coordinate in xyz.T]
        )
        density = cKDTree(centroids).query_ball_point(
            centroids, p.outlier_radius_mm, return_length=True
        )
        xyz = xyz[cast(np.ndarray, density)[inverse] >= p.outlier_neighbor_voxels + 1]
        if len(xyz) < 3:
            return None
        u, v, n = plane_basis(plane)
        basis = np.column_stack((u, v))
        xy = xyz @ basis
        h = xyz @ n + plane.offset_mm
        if p.measurement_mode == "occupancy_hull":
            planar_cells = np.floor(xy / p.grid_mm).astype(np.int64)
            planar_cells -= planar_cells.min(axis=0)
            shape = planar_cells.max(axis=0) + 1
            if shape.prod() > 25_000_000:
                raise ValueError("Measurement occupancy exceeds workspace limit")
            mask = np.zeros(tuple(shape[::-1]), np.uint8)
            mask[planar_cells[:, 1], planar_cells[:, 0]] = 1
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            radius = p.footprint_opening_cells
            if radius:
                mask = cv2.morphologyEx(
                    mask,
                    cv2.MORPH_OPEN,
                    np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
                )
            keep = mask[planar_cells[:, 1], planar_cells[:, 0]] > 0
            if np.count_nonzero(keep) < 3:
                return None
            xy = xy[keep]
            h = h[keep]
            result = envelope(xy, p.extent_quantile)
            if result is None:
                return None
            center, axis, sides = result
            height = float(np.quantile(h, p.height_quantile))
            return Cuboid(
                tuple(basis @ center - n * plane.offset_mm),
                tuple(basis @ axis),
                float(sides[0]),
                float(sides[1]),
                self.height_with_evidence(xy, h, height),
            )
        orient = envelope(xy, 0)
        if orient is None:
            return None
        center, axis, observed_sides = orient
        hull = cv2.convexHull(xy.astype(np.float32))
        ratio = cv2.contourArea(hull) / float(observed_sides.prod())
        # Supported straight edges are an optional noise reduction, not a
        # requirement for arbitrary shapes. Curves and pointed outlines use
        # their density-filtered observed enclosing envelope unchanged.
        if ratio < p.flat_outline_ratio:
            maxima = np.quantile(h, p.height_quantile)
            return Cuboid(
                tuple(basis @ center - n * plane.offset_mm),
                tuple(basis @ axis),
                float(observed_sides[0]),
                float(observed_sides[1]),
                self.height_with_evidence(xy, h, maxima),
            )
        other = np.array([-axis[1], axis[0]])
        rotation = np.column_stack((axis, other))
        rotated = xy @ rotation
        bounds = []
        for dimension in range(2):
            cross = np.floor(rotated[:, 1 - dimension] / p.edge_cell_mm).astype(
                np.int64
            )
            _, membership = np.unique(cross, return_inverse=True)
            side = []
            for sign in [-1, 1]:
                extrema = np.full(membership.max() + 1, -np.inf)
                np.maximum.at(extrema, membership, sign * rotated[:, dimension])
                value = supported_upper(
                    extrema,
                    p.edge_band_mm,
                    p.edge_window_mm,
                    p.edge_quantile,
                    p.minimum_edge_cells,
                )
                if value is None:
                    return None
                side.append(sign * value)
            bounds.append(side)
        low = np.array([b[0] for b in bounds])
        high = np.array([b[1] for b in bounds])
        sides = high - low
        if np.min(sides) <= 1e-6:
            return None
        _, membership = np.unique(
            np.floor(xy / p.edge_cell_mm).astype(np.int64), axis=0, return_inverse=True
        )
        maxima = np.full(membership.max() + 1, -np.inf)
        np.maximum.at(maxima, membership, h)
        height = supported_upper(
            maxima,
            p.height_band_mm,
            p.height_window_mm,
            p.height_edge_quantile,
            p.minimum_height_cells,
        )
        height = self.height_with_evidence(xy, h, height)
        center = ((low + high) / 2) @ rotation.T
        if sides[0] < sides[1]:
            axis = other
            sides = sides[::-1]
        base = basis @ center - n * plane.offset_mm
        return Cuboid(
            tuple(base), tuple(basis @ axis), float(sides[0]), float(sides[1]), height
        )

    def upper_height_evidence(self, box, parcel, plane):
        """Abstain when coherent original returns contradict a lower height.

        A dense lower platform must not dilute a sparse upper wall into a known lower
        height. Use the same observed voxel representatives and physical connectivity
        radius as spatial proposals, including sparsely sampled surfaces. This never
        substitutes a higher estimate.
        """
        if box is None or box.height_mm is None:
            return box
        p = self.p
        xyz = parcel.xyz_mm
        height = xyz @ np.asarray(plane.normal) + plane.offset_mm
        higher = xyz[height > box.height_mm + p.height_band_mm]
        minimum = max(3, p.minimum_height_cells)
        if len(higher) < minimum:
            return box
        _, inverse, counts = np.unique(
            np.floor(higher / p.spatial_voxel_mm).astype(np.int64),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        if len(counts) < minimum:
            return box
        centers = np.column_stack(
            [
                np.bincount(inverse, weights=coordinate) / counts
                for coordinate in higher.T
            ]
        )
        support = cKDTree(centers).query_ball_point(
            centers, p.spatial_radius_mm, return_length=True
        )
        return replace(box, height_mm=None) if np.any(support >= minimum) else box

    def measure(self, parcel: PointCloud, plane: SupportPlane):
        if self.p.measurement_mode in {"supported_boundary", "occupancy_hull"}:
            return self.upper_height_evidence(
                self.supported_measure(parcel, plane), parcel, plane
            )
        p = self.p
        u, v, n = plane_basis(plane)
        xyz = parcel.xyz_mm
        if p.measurement_neighbors > 1 and len(xyz) >= 3:
            count = min(p.measurement_neighbors, len(xyz))
            distances, neighbors = cKDTree(xyz).query(xyz, k=count, workers=1)
            local = xyz[neighbors].astype(float)
            local[distances > p.measurement_radius_mm] = np.nan
            xyz = np.nanmedian(local, axis=1)
        xy = xyz @ np.column_stack((u, v))
        height = xyz @ n + plane.offset_mm
        # Exclude isolated 2D cells before fitting extents. Preserve nonrectangular
        # outlines: density support is local, independent of edge orientation.
        cells = np.floor(xy / p.grid_mm).astype(np.int64)
        unique, inverse, counts = np.unique(
            cells, axis=0, return_inverse=True, return_counts=True
        )
        keep = counts[inverse] >= 2
        if np.count_nonzero(keep) < 3:
            return None
        result = envelope(xy[keep], p.extent_quantile)
        if result is None:
            return None
        center, axis, sides = result
        h = float(np.quantile(height[keep], p.height_quantile))
        h = self.height_with_evidence(xy[keep], height[keep], h)
        if p.height_estimator == "observed_patch":
            h = observed_patch_height(xyz, plane, h, asdict(p), p.height_patch_fraction)
        base = u * center[0] + v * center[1] - n * plane.offset_mm
        length_axis = u * axis[0] + v * axis[1]
        return self.upper_height_evidence(
            Cuboid(
                tuple(base), tuple(length_axis), float(sides[0]), float(sides[1]), h
            ),
            parcel,
            plane,
        )


def create_components(configuration):
    p = Parameters(**configuration)
    for field in fields(p):
        value = getattr(p, field.name)
        default = field.default
        if default is None:
            if value is not None and (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid {field.name}")
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError(f"Invalid {field.name}")
        elif isinstance(default, bool):
            if type(value) not in (bool,):
                raise ValueError(f"Invalid {field.name}")
        elif (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid {field.name}")
        elif isinstance(default, int) and type(value) not in (int,):
            raise ValueError(f"Invalid {field.name}")
    if any(
        getattr(p, key) < 0
        for key in [
            "measurement_neighbors",
            "closing_cells",
            "opening_cells",
            "image_margin_px",
            "image_contrast",
            "depth_border_margin_px",
        ]
    ):
        raise ValueError("Negative support configuration")
    if any(
        getattr(p, key) <= 0
        for key in [
            "measurement_radius_mm",
            "grabcut_context",
            "minimum_points",
            "minimum_cells",
            "minimum_span_mm",
            "minimum_occlusion_cells",
            "occlusion_depth_mm",
            "depth_border_min_cells",
        ]
    ):
        raise ValueError("Invalid support configuration")
    if any(
        not 0 <= getattr(p, key) <= 1
        for key in [
            "occlusion_fraction",
            "interior_occlusion_fraction",
            "contrast_fraction",
            "flat_outline_ratio",
            "image_seed_fraction",
            "image_explanation_fraction",
        ]
    ):
        raise ValueError("Invalid support fraction")
    if p.recovery_conflict_policy not in {"merge", "fallback"}:
        raise ValueError("Invalid recovery conflict policy")
    if p.recovery_depth_gap_mm is not None and p.recovery_depth_gap_mm <= 0:
        raise ValueError("Invalid recovery depth gap")
    if not 0 <= p.core_height_fraction < 1:
        raise ValueError("Invalid core fraction")
    if p.core_assignment not in {"elevated_only", "nearest_3d", "nearest_planar"}:
        raise ValueError("Invalid observed-core assignment")
    if (
        p.spatial_voxel_mm <= 0
        or p.spatial_radius_mm <= 0
        or p.spatial_min_neighbors < 0
    ):
        raise ValueError("Invalid spatial connectivity configuration")
    if (
        p.virtual_perspective_margin_px is not None
        and p.virtual_perspective_margin_px < 0
    ):
        raise ValueError("Invalid virtual Perspective margin")
    if p.virtual_perspective_min_cells <= 0:
        raise ValueError("Invalid virtual Perspective support")
    if (
        p.metric_occlusion_fraction is not None
        and not 0 <= p.metric_occlusion_fraction <= 1
    ):
        raise ValueError("Invalid metric occlusion fraction")
    if p.metric_silhouette_padding_px is not None and (
        p.metric_silhouette_padding_px < 0 or p.visibility_mode != "grabcut"
    ):
        raise ValueError(
            "Metric silhouette requires image eligibility and nonnegative padding"
        )
    if p.metric_silhouette_min_cells <= 0:
        raise ValueError("Invalid metric silhouette support")
    if p.partition_radius_mm is not None:
        if not 0 < p.partition_radius_mm < p.spatial_radius_mm:
            raise ValueError(
                "Partition radius must be positive and narrower than proposal connectivity"
            )
        if p.visibility_mode != "grabcut":
            raise ValueError("Partitioning requires image-backed eligibility")
    if not 0 < p.partition_minimum_child_fraction <= 0.5:
        raise ValueError("Invalid partition child fraction")
    if not 0 < p.partition_minimum_seed_coverage <= 1:
        raise ValueError("Invalid partition seed coverage")
    if not 0 <= p.partition_maximum_shared_foreground <= 1:
        raise ValueError("Invalid shared partition foreground fraction")
    if p.height_estimator not in {"quantile", "observed_patch"}:
        raise ValueError("Invalid height estimator")
    if (
        not 0 < p.height_patch_fraction <= 1
        or p.height_patch_max_slope <= 0
        or p.height_patch_residual_mm <= 0
    ):
        raise ValueError("Invalid observed height-patch support")
    if p.height_estimator != "quantile" and (
        p.measurement_mode != "raw_quantile" or p.measurement_neighbors
    ):
        raise ValueError("Observed height patch requires unsmoothed raw measurement")
    if p.measurement_mode not in {
        "raw_quantile",
        "supported_boundary",
        "occupancy_hull",
    }:
        raise ValueError("Invalid measurement mode")
    if any(
        getattr(p, k) <= 0
        for k in [
            "outlier_voxel_mm",
            "outlier_radius_mm",
            "outlier_neighbor_voxels",
            "edge_cell_mm",
            "edge_band_mm",
            "edge_window_mm",
            "minimum_edge_cells",
            "height_band_mm",
            "height_window_mm",
            "minimum_height_cells",
            "minimum_height_area_mm2",
            "minimum_height_span_mm",
        ]
    ):
        raise ValueError("Invalid boundary support configuration")
    if not 0 <= p.edge_quantile <= 1 or not 0 <= p.height_edge_quantile <= 1:
        raise ValueError("Invalid boundary quantile")
    if (
        p.visibility_mode not in {"depth_only", "grabcut"}
        or p.grabcut_scale < 1
        or p.grabcut_iterations < 1
    ):
        raise ValueError("Invalid image visibility configuration")
    if (
        p.proposal_mode not in {"plane_occupancy", "image_height", "spatial_components"}
        or p.image_grid_px < 1
        or p.median_cells < 1
        or p.median_cells % 2 == 0
        or p.opening_cells < 0
    ):
        raise ValueError("Invalid image proposal configuration")
    if (
        p.grid_mm <= 0
        or p.elevation_mm < 0
        or (p.maximum_height_mm is not None and p.maximum_height_mm <= p.elevation_mm)
    ):
        raise ValueError("Invalid spatial configuration")
    if not 0 <= p.extent_quantile < 0.5 or not 0 <= p.height_quantile <= 1:
        raise ValueError("Invalid quantiles")
    if p.visibility_grid_px < 1 or p.closing_cells < 0:
        raise ValueError("Invalid raster configuration")
    algorithm = Algorithm(p)
    return Components(algorithm.find_candidates, algorithm.measure)
