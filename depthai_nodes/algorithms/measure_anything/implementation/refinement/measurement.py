"""Output-only support-plane measurement with optional observed boundary fitting.

Detection continues to use geometry.measure and its original parameters. The optional
footprint fit uses observed returns, without object-size priors or inferred surfaces.
Every original voxel-supported feature can veto tail trimming.
"""

import warnings
from dataclasses import replace
from typing import cast

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..callbacks import Cuboid, PointCloud, SupportPlane
from ..scene import Vec3
from . import geometry


def measure_in_observed_frame(parcel, plane, **parameters):
    """Place the same observations in a support-aligned, cloud-centered frame.

    The principal observed footprint axis anchors the numerical grid. This supplies no
    dimensions or missing surfaces. Return geometry in the original scene coordinates;
    the detector never uses this frame or these parameters.
    """
    xyz = parcel.xyz_mm.astype(float)
    if len(xyz) < 3 or not np.isfinite(xyz).all():
        return measure(parcel, plane, **parameters)
    origin = xyz.mean(axis=0)
    centered = xyz - origin
    normal = np.asarray(plane.normal, dtype=float)
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    support_axes = np.stack((tangent, np.cross(normal, tangent)))
    xy = centered @ support_axes.T
    _, eigenvectors = np.linalg.eigh(xy.T @ xy)
    principal = eigenvectors[:, -1] @ support_axes
    axes = np.stack((principal, np.cross(normal, principal), normal))
    local = (centered @ axes.T).astype(np.float32)
    local.flags.writeable = False
    local_frame = "output_measurement_local"
    cuboid = measure(
        PointCloud(local, local_frame),
        SupportPlane(
            (0.0, 0.0, 1.0),
            float(plane.offset_mm + origin @ normal),
            local_frame,
        ),
        **parameters,
    )
    if cuboid is None:
        return None
    return replace(
        cuboid,
        base_center_mm=tuple(np.asarray(cuboid.base_center_mm) @ axes + origin),
        length_axis=tuple(np.asarray(cuboid.length_axis) @ axes),
    )


def _has_observed_span(points, minimum):
    """Whether any observed 3D pair spans minimum, without a pair-distance array."""
    ranges = np.ptp(points, axis=0)
    if np.max(ranges) >= minimum:
        return True
    if np.linalg.norm(ranges) < minimum:
        return False
    tree = cKDTree(points)
    # count_neighbors includes both orders and self-pairs. A missing pair is
    # at or beyond minimum. This has bounded memory even on a dense patch.
    return tree.count_neighbors(tree, np.nextafter(minimum, 0.0)) < len(points) ** 2


def _point_rectangle(xy, quantile, band, protected, feature_quantile):
    """Minimize a trimmed observed footprint while preserving supported tails."""
    origin = np.mean(xy, axis=0)
    centered = xy - origin
    hull = cv2.convexHull(cast(np.ndarray, np.float32(centered))).reshape(-1, 2)
    if len(hull) < 3:
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.rad2deg(np.arctan2(edges[:, 1], edges[:, 0])) % 90

    def fit(angle):
        rotation = geometry._rectangle_axes(angle)
        projected = centered @ rotation.T
        low, high = np.quantile(projected, [quantile, 1 - quantile], axis=0)
        if protected is not None and np.any(protected):
            supported = projected[protected]
            for axis in range(2):
                for sign, bounds in [(-1, low), (1, high)]:
                    values = sign * supported[:, axis]
                    outside = values > sign * bounds[axis] + band
                    if np.any(outside):
                        edge = values[outside].max()
                        # Stay on observed samples; the band limits noise at a
                        # supported feature's own boundary, never its length.
                        local = values[values >= edge - band]
                        bounds[axis] = sign * np.quantile(local, feature_quantile)
        sides = high - low
        return float(np.prod(sides)), rotation, low, high

    coarse = np.unique(np.r_[0.0, angles, np.arange(0.0, 90.0, 3.0)])
    best = min(coarse, key=lambda angle: fit(angle)[0])
    fine = np.r_[best, best + np.arange(-2.5, 3.0, 0.5)]
    angle = min(fine, key=lambda angle: fit(angle)[0])
    _, rotation, low, high = fit(angle)
    return origin, rotation, low, high


def _refine_orientation(xyz, plane, original, parameters, step):
    """Refine the original trimmed-area search without discarding seed geometry."""
    normal = np.asarray(plane.normal)
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    axes = np.stack((tangent, np.cross(normal, tangent)))
    footprint = xyz.astype(float) @ axes.T
    origin = footprint.mean(axis=0)
    xy = footprint - origin
    _, membership, counts = np.unique(
        np.floor(xy / parameters["outlier_voxel_size_mm"]),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    low_rank = int(len(counts) * parameters["orientation_tail_fraction"])
    high_rank = len(counts) - low_rank - 1
    if low_rank == 0 or high_rank - low_rank < 2:
        return original
    centers = np.column_stack(
        [np.bincount(membership, weights=a) / counts for a in xy.T]
    )
    seed = np.asarray(original.length_axis) @ axes.T
    seed_angle = np.rad2deg(np.arctan2(seed[1], seed[0])) % 90

    def area(angle):
        projected = centers @ geometry._rectangle_axes(angle).T
        projected.partition((low_rank, high_rank), axis=0)
        return float(np.prod(projected[high_rank] - projected[low_rank]))

    angle = min(
        np.r_[seed_angle, seed_angle + np.arange(-0.5, 0.5 + step / 2, step)], key=area
    )
    rotation = geometry._rectangle_axes(angle)
    projected = xy @ rotation.T
    low, high = geometry._footprint_bounds(
        projected,
        parameters["outlier_voxel_size_mm"],
        parameters["footprint_edge_band_mm"],
        parameters["min_footprint_edge_cells"],
        parameters["min_footprint_side_mm"],
        quantile=parameters["footprint_edge_quantile"],
        quantile_window_mm=parameters["extent_quantile_window_mm"],
        preserve_separated_extents=parameters["preserve_separated_extents"],
    )
    seed_axes = np.stack((original.length_axis, np.cross(normal, original.length_axis)))
    seed_points = (xyz.astype(float) - original.base_center_mm) @ seed_axes.T
    admitted = np.all(
        np.abs(seed_points) <= [original.length_mm / 2, original.width_mm / 2], axis=1
    )
    band = parameters["footprint_edge_band_mm"]
    if np.any(admitted) and (
        np.any(projected[admitted].min(axis=0) < low - band)
        or np.any(projected[admitted].max(axis=0) > high + band)
    ):
        return original
    length, width = high - low
    if min(length, width) < parameters["min_footprint_side_mm"]:
        return original
    axis = rotation[0]
    if width > length:
        length, width, axis = width, length, rotation[1]
    direction = axis @ axes
    if direction[np.argmax(np.abs(direction))] < 0:
        direction *= -1
    center = (((low + high) / 2) @ rotation + origin) @ axes - plane.offset_mm * normal
    return Cuboid(
        cast(Vec3, tuple(map(float, center))),
        cast(Vec3, tuple(map(float, direction))),
        float(length),
        float(width),
        original.height_mm,
    )


def measure(
    parcel,
    plane,
    *,
    outlier_voxel_size_mm,
    outlier_radius_mm,
    outlier_min_neighbor_voxels,
    footprint_edge_band_mm,
    min_footprint_edge_cells,
    min_footprint_side_mm,
    min_height_mm,
    height_support_band_mm,
    min_height_support_voxels,
    footprint_edge_quantile=None,
    height_cell_quantile=None,
    orientation_tail_fraction=0.0,
    height_point_quantile=None,
    extent_quantile_window_mm=None,
    preserve_separated_extents=False,
    point_support_radius_mm=None,
    point_support_min_neighbors=3,
    point_support_spacing_scale=None,
    footprint_point_quantile=None,
    preserve_feature_radius_mm=None,
    preserve_feature_min_neighbors=5,
    height_top_window_mm=None,
    height_upper_witness=False,
    height_witness_min_ratio=1.0,
    orientation_search_step_deg=None,
    height_extent_window_mm=None,
    height_witness_min_points=3,
    height_witness_min_span_mm=0.0,
):
    """Measure supplied observations; optional filters never see TRAIN labels."""
    for name, value in [
        ("point_support_radius_mm", point_support_radius_mm),
        ("preserve_feature_radius_mm", preserve_feature_radius_mm),
        ("point_support_spacing_scale", point_support_spacing_scale),
        ("height_top_window_mm", height_top_window_mm),
        ("height_witness_min_ratio", height_witness_min_ratio),
        ("orientation_search_step_deg", orientation_search_step_deg),
        ("height_extent_window_mm", height_extent_window_mm),
    ]:
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(name + " must be positive and finite")
    for name, value in [
        ("point_support_min_neighbors", point_support_min_neighbors),
        ("preserve_feature_min_neighbors", preserve_feature_min_neighbors),
    ]:
        if type(value) not in (int,) or value < 1:
            raise ValueError(name + " must be a positive integer")
    if footprint_point_quantile is not None and (
        not np.isfinite(footprint_point_quantile)
        or not 0 <= footprint_point_quantile < 0.5
    ):
        raise ValueError("footprint_point_quantile must be in [0, 0.5)")
    if point_support_spacing_scale is not None and point_support_radius_mm is None:
        raise ValueError("Adaptive spacing requires point support filtering")
    if preserve_feature_radius_mm is not None and footprint_point_quantile is None:
        raise ValueError("Feature preservation requires a point-quantile footprint")
    if type(height_upper_witness) not in (bool,):
        raise ValueError("height_upper_witness must be boolean")
    if type(height_witness_min_points) not in (int,) or height_witness_min_points < 3:
        raise ValueError("height_witness_min_points must be an integer of at least 3")
    if not np.isfinite(height_witness_min_span_mm) or height_witness_min_span_mm < 0:
        raise ValueError("height_witness_min_span_mm must be nonnegative and finite")
    if (
        orientation_search_step_deg is not None
        and not 0.01 <= orientation_search_step_deg <= 0.5
    ):
        raise ValueError("Orientation refinement step must be in [0.01, 0.5] degrees")
    parameters: dict = dict(
        outlier_voxel_size_mm=outlier_voxel_size_mm,
        outlier_radius_mm=outlier_radius_mm,
        outlier_min_neighbor_voxels=outlier_min_neighbor_voxels,
        footprint_edge_band_mm=footprint_edge_band_mm,
        min_footprint_edge_cells=min_footprint_edge_cells,
        min_footprint_side_mm=min_footprint_side_mm,
        min_height_mm=min_height_mm,
        height_support_band_mm=height_support_band_mm,
        min_height_support_voxels=min_height_support_voxels,
        footprint_edge_quantile=footprint_edge_quantile,
        height_cell_quantile=height_cell_quantile,
        orientation_tail_fraction=orientation_tail_fraction,
        height_point_quantile=height_point_quantile,
        extent_quantile_window_mm=extent_quantile_window_mm,
        preserve_separated_extents=preserve_separated_extents,
    )
    if point_support_radius_mm is not None or preserve_feature_radius_mm is not None:
        warnings.warn(
            "The raw-density and tighter feature-radius trials are retired: "
            "they deleted coherent mixed-density observations. Current output "
            "fitting preserves all original voxel-supported geometry. Replay "
            "those ablations only with their pinned source revision.",
            RuntimeWarning,
            stacklevel=2,
        )
    xyz = parcel.xyz_mm
    original = geometry.measure(parcel, plane, **parameters)
    if original is None:
        return None
    if (
        footprint_point_quantile is None
        and height_top_window_mm is None
        and not height_upper_witness
        and orientation_search_step_deg is None
        and height_extent_window_mm is None
    ):
        return original
    # The same frozen geometric noise rejection defines which observations
    # reach the alternative boundary fit. No missing geometry is filled.
    centers, membership = geometry._voxel_centroids(xyz, outlier_voxel_size_mm)
    counts = cKDTree(centers).query_ball_point(
        centers, outlier_radius_mm, return_length=True
    )
    xyz = xyz[(counts - 1 >= outlier_min_neighbor_voxels)[membership]]
    if len(xyz) < 3:
        return None
    if orientation_search_step_deg is not None:
        original = _refine_orientation(
            xyz, plane, original, parameters, orientation_search_step_deg
        )
    normal = np.asarray(plane.normal)
    length_axis = np.asarray(original.length_axis)
    axes = np.stack((length_axis, np.cross(normal, length_axis)))
    xy = xyz.astype(float) @ axes.T
    heights = xyz.astype(float) @ normal + plane.offset_mm
    if height_extent_window_mm is not None:
        # Reproduce the original support-frame height grid independently of
        # footprint orientation and its quantile window.
        tangent = np.eye(3)[np.argmin(np.abs(normal))]
        tangent -= (tangent @ normal) * normal
        tangent /= np.linalg.norm(tangent)
        fixed_axes = np.stack((tangent, np.cross(normal, tangent)))
        height_xy, height_values, _ = geometry.ops.supported_footprint(
            xyz,
            np.arange(len(xyz)),
            np.ones(len(xyz), dtype=bool),
            fixed_axes,
            normal,
            plane.offset_mm,
        )
        height = geometry._supported_height(
            height_xy,
            height_values,
            voxel_size_mm=outlier_voxel_size_mm,
            min_height_mm=min_height_mm,
            band_mm=height_support_band_mm,
            min_support_voxels=min_height_support_voxels,
            quantile=height_cell_quantile,
            point_quantile=height_point_quantile,
            quantile_window_mm=height_extent_window_mm,
            preserve_separated_extents=preserve_separated_extents,
        )
        original = replace(original, height_mm=height)
    column_height = original.height_mm
    if height_top_window_mm is not None:
        height_parameters: dict = dict(
            voxel_size_mm=outlier_voxel_size_mm,
            min_height_mm=min_height_mm,
            band_mm=height_support_band_mm,
            min_support_voxels=min_height_support_voxels,
            quantile=height_cell_quantile,
            quantile_window_mm=(
                height_extent_window_mm
                if height_extent_window_mm is not None
                else extent_quantile_window_mm
            ),
            preserve_separated_extents=preserve_separated_extents,
        )
        upper = geometry._supported_height(
            xy, heights, point_quantile=None, **height_parameters
        )
        if upper is not None:
            # Only a LOWER selection boundary: a genuine higher observation is
            # never clipped to the preliminary height or to an object ceiling.
            top = heights >= upper - height_top_window_mm
            fitted = geometry._supported_height(
                xy[top],
                heights[top],
                point_quantile=height_point_quantile,
                **height_parameters,
            )
            if fitted is not None:
                original = replace(original, height_mm=fitted)
    if height_upper_witness and (
        column_height is None
        or heights.max() >= column_height * height_witness_min_ratio
    ):
        high_mask = (
            heights > original.height_mm + height_support_band_mm
            if original.height_mm is not None
            else heights >= min_height_mm
        )
        # A high singleton must not borrow neighbors from a lower surface.
        # Distinct upper coordinates can support a fin/edge without needing
        # a horizontal cap or a particular projected area.
        higher = np.unique(xyz[high_mask], axis=0)
        if len(higher) >= height_witness_min_points:
            tree = cKDTree(higher)
            counts = tree.query_ball_point(
                higher, outlier_radius_mm, return_length=True
            )
            # Coordinate jitter at one location is not independent support.
            # New configurations require a local observed 3D span of one
            # existing outlier voxel. This is neither an XY area requirement
            # nor an upper height boundary; a narrow vertical edge can pass.
            supported = cast(np.ndarray, counts >= height_witness_min_points)
            if height_witness_min_span_mm > 0:
                # Materialize only one local neighborhood at a time.
                for index in np.flatnonzero(supported):
                    rows = tree.query_ball_point(higher[index], outlier_radius_mm)
                    supported[index] = _has_observed_span(
                        higher[rows].astype(float), height_witness_min_span_mm
                    )
            if np.any(supported):
                # Vertical fins, thin stems and curved tops are legitimate.
                # Use coherent 3D returns; require no horizontal cap or XY area.
                values = higher[supported].astype(float) @ normal + plane.offset_mm
                top = values[values >= values.max() - height_support_band_mm]
                quantile = (
                    height_point_quantile if height_point_quantile is not None else 1.0
                )
                candidate_height = float(np.quantile(top, quantile))
                if (
                    column_height is None
                    or candidate_height >= column_height * height_witness_min_ratio
                ):
                    # The ratio diagnoses severe dilution of the observed
                    # column statistic; the returned height is still entirely
                    # supported by observed returns, with no inferred surface.
                    original = replace(original, height_mm=candidate_height)
    if footprint_point_quantile is None:
        return original
    # Do not impose a second, denser sampling requirement on a real appendage.
    # Every observation admitted by the original voxel support can veto a
    # quantile trim beyond the configured noise band, even in a tiny minority.
    protected = np.ones(len(xyz), dtype=bool)
    result = _point_rectangle(
        xy,
        footprint_point_quantile,
        footprint_edge_band_mm,
        protected,
        footprint_edge_quantile if footprint_edge_quantile is not None else 1.0,
    )
    if result is None:
        return original
    origin, rotation, low, high = result
    length, width = high - low
    if min(length, width) < min_footprint_side_mm:
        return original
    axis_xy = rotation[0]
    if width > length:
        length, width = width, length
        axis_xy = rotation[1]
    direction = axis_xy @ axes
    if direction[np.argmax(np.abs(direction))] < 0:
        direction *= -1
    center = (((low + high) / 2) @ rotation + origin) @ axes - plane.offset_mm * normal
    return Cuboid(
        cast(Vec3, tuple(map(float, center))),
        cast(Vec3, tuple(map(float, direction))),
        float(length),
        float(width),
        original.height_mm,
    )
