"""Observed column heights and spatially independent upper features.

The column control isolates frozen D v212's height calculation from footprint fitting.
Optional independent upper support uses occupied 3D cells, not raw point multiplicity.
All fits use original observed returns and the supplied plane.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from ..refinement import geometry
from ..refinement.measurement import _has_observed_span


@dataclass(frozen=True)
class HeightParameters:
    voxel_mm: float = 8.0
    radius_mm: float = 24.0
    minimum_neighbors: int = 2
    minimum_height_mm: float = 8.0
    point_quantile: float | None = 0.5
    cell_quantile: float | None = 0.25
    window_mm: float = 35.0
    band_mm: float = 12.0
    minimum_cells: int = 3
    witness_ratio: float | None = 1.75
    witness_span_mm: float = 8.0
    independent_upper_support: bool = False
    upper_cell_mm: float = 8.0
    upper_radius_mm: float = 24.0
    upper_minimum_cells: int = 3
    upper_span_mm: float = 8.0
    upper_band_mm: float = 12.0
    upper_quantile: float = 0.5

    def __post_init__(self):
        for name in [
            "voxel_mm",
            "radius_mm",
            "minimum_height_mm",
            "window_mm",
            "band_mm",
            "upper_cell_mm",
            "upper_radius_mm",
            "upper_band_mm",
        ]:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        for name in ["witness_span_mm", "upper_span_mm"]:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be nonnegative and finite")
        for name, minimum in [
            ("minimum_neighbors", 0),
            ("minimum_cells", 3),
            ("upper_minimum_cells", 3),
        ]:
            if type(getattr(self, name)) not in (int,) or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        for name in ["point_quantile", "cell_quantile", "upper_quantile"]:
            value = getattr(self, name)
            if value is None and name != "upper_quantile":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not 0 <= cast(float, value) <= 1
            ):
                raise ValueError(f"{name} must be a quantile in [0, 1]")
        if self.witness_ratio is not None and (
            isinstance(self.witness_ratio, bool)
            or not isinstance(self.witness_ratio, Real)
            or not math.isfinite(self.witness_ratio)
            or self.witness_ratio < 1
        ):
            raise ValueError("witness_ratio must be None or finite and at least 1")
        if type(self.independent_upper_support) not in (bool,):
            raise ValueError("independent_upper_support must be boolean")


class HeightEstimator:
    def __init__(self, parameters):
        self.p = HeightParameters(**parameters)

    def __call__(self, parcel, plane):
        if len(parcel.xyz_mm) < 3:
            return None
        p = self.p
        observed = prepare(
            parcel.xyz_mm,
            plane,
            p.voxel_mm,
            p.radius_mm,
            p.minimum_neighbors,
            p.minimum_height_mm,
        )
        height = column_height(
            observed,
            point_quantile=p.point_quantile,
            cell_quantile=p.cell_quantile,
            window=p.window_mm,
            witness_ratio=p.witness_ratio,
            band=p.band_mm,
            witness_span=p.witness_span_mm,
            minimum_cells=p.minimum_cells,
        )
        if p.independent_upper_support:
            height, _ = spatial_witness(
                observed,
                height,
                cell=p.upper_cell_mm,
                radius=p.upper_radius_mm,
                minimum_cells=p.upper_minimum_cells,
                span=p.upper_span_mm,
                band=p.upper_band_mm,
                quantile=p.upper_quantile,
            )
        return height


def prepare(
    xyz, plane, voxel=8.0, radius=24.0, minimum_neighbors=2, minimum_height=8.0
):
    centers, membership = geometry._voxel_centroids(xyz, voxel)
    count = cKDTree(centers).query_ball_point(
        centers, radius, return_length=True, workers=1
    )
    xyz = xyz[cast(np.ndarray, count - 1 >= minimum_neighbors)[membership]]
    normal = np.asarray(plane.normal)
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    axes = np.stack((tangent, np.cross(normal, tangent)))
    xy, heights, _ = geometry.ops.supported_footprint(
        xyz,
        np.arange(len(xyz)),
        np.ones(len(xyz), dtype=bool),
        axes,
        normal,
        plane.offset_mm,
    )
    raw_height = xyz.astype(float) @ normal + plane.offset_mm
    return dict(
        xyz=xyz,
        xy=xy,
        heights=heights,
        raw_height=raw_height,
        normal=normal,
        offset=plane.offset_mm,
        voxel=voxel,
        radius=radius,
        minimum_height=minimum_height,
        maxima={},
    )


def column_height(
    prepared,
    *,
    point_quantile: float | None = 0.5,
    cell_quantile: float | None = 0.25,
    window=35.0,
    witness_ratio: float | None = 1.75,
    band=12.0,
    witness_span=8.0,
    minimum_cells=3,
):
    """D's fixed-support-frame height calculation, without its footprint fit."""
    if len(prepared["xyz"]) < 3:
        return None
    key = (point_quantile, prepared["voxel"])
    if key not in prepared["maxima"]:
        prepared["maxima"][key] = (
            geometry.ops.height_maxima(
                prepared["xy"],
                prepared["heights"],
                prepared["voxel"],
                prepared["minimum_height"],
            )
            if point_quantile is None
            else geometry.ops.height_quantiles(
                prepared["xy"],
                prepared["heights"],
                prepared["voxel"],
                prepared["minimum_height"],
                point_quantile,
            )
        )
    values = prepared["maxima"][key]
    height = (
        geometry._supported_extreme(
            values.copy(),
            band,
            minimum_cells,
            quantile=cell_quantile,
            quantile_window_mm=window,
            preserve_separated_extents=True,
        )
        if len(values) >= minimum_cells
        else None
    )
    if witness_ratio is None:
        return height
    raw = prepared["raw_height"]
    column = height
    if column is None or raw.max() >= column * witness_ratio:
        high = (
            raw > height + band
            if height is not None
            else raw >= prepared["minimum_height"]
        )
        higher = np.unique(prepared["xyz"][high], axis=0)
        if len(higher) >= 3:
            tree = cKDTree(higher)
            count = tree.query_ball_point(
                higher, prepared["radius"], return_length=True, workers=1
            )
            supported = count >= 3
            if witness_span > 0:
                for index in np.flatnonzero(supported):
                    rows = tree.query_ball_point(
                        higher[index], prepared["radius"], workers=1
                    )
                    cast(np.ndarray, supported)[index] = _has_observed_span(
                        higher[rows].astype(float), witness_span
                    )
            if np.any(supported):
                values = (
                    higher[supported].astype(float) @ prepared["normal"]
                    + prepared["offset"]
                )
                top = values[values >= values.max() - band]
                candidate = float(
                    np.quantile(
                        top, point_quantile if point_quantile is not None else 1.0
                    )
                )
                if column is None or candidate >= column * witness_ratio:
                    height = candidate
    return height


def spatial_witness(
    prepared,
    baseline,
    *,
    cell=8.0,
    radius=24.0,
    minimum_cells=3,
    span=8.0,
    band=12.0,
    quantile=0.5,
):
    raw = prepared["raw_height"]
    higher = (
        prepared["xyz"][raw > baseline + band]
        if baseline is not None
        else prepared["xyz"][raw >= prepared["minimum_height"]]
    )
    if len(higher) < minimum_cells:
        return baseline, dict(
            reason="too_few_observed_upper_points", upper_point_count=len(higher)
        )
    centers, membership = geometry._voxel_centroids(higher, cell)
    if len(centers) < minimum_cells:
        return baseline, dict(
            reason="too_few_independent_upper_cells", upper_cell_count=len(centers)
        )
    tree = cKDTree(centers)
    supported = (
        tree.query_ball_point(centers, radius, return_length=True, workers=1)
        >= minimum_cells
    )
    for index in np.flatnonzero(supported):
        rows = tree.query_ball_point(centers[index], radius, workers=1)
        cast(np.ndarray, supported)[index] = _has_observed_span(
            centers[cast(list[int], rows)], span
        )
    if not np.any(supported):
        return baseline, dict(
            reason="no_spatially_supported_upper_feature", upper_cell_count=len(centers)
        )
    heights = higher.astype(float) @ prepared["normal"] + prepared["offset"]
    counts = np.bincount(membership, minlength=len(centers))
    ordered = heights[np.lexsort((heights, membership))]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    middle = (counts - 1) / 2
    values = (
        ordered[starts + np.floor(middle).astype(int)]
        + ordered[starts + np.ceil(middle).astype(int)]
    ) / 2
    values = values[supported]
    top = values[values >= values.max() - band]
    height = float(np.quantile(top, quantile))
    return height, dict(
        reason="observed_independent_upper_feature",
        upper_cell_count=len(centers),
        supported_upper_cells=int(np.count_nonzero(supported)),
        highest_supported_cell_mm=float(values.max()),
        top_cell_count=len(top),
        baseline_height_mm=baseline,
    )
