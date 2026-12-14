"""Experimental observed cap witnesses for a conservative column-height output.

A local quadratic fit supplies a consistency check only. Output heights come from actual
observed cell medians, never a fitted vertex or hidden surface. Flat patches, slopes,
edges and failed fits retain the column control unchanged.
"""

import math
from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CurvatureParameters:
    cell_mm: float = 8.0
    small_radius_mm: float = 48.0
    large_radius_mm: float = 80.0
    minimum_unique_returns: int = 2
    minimum_fit_cells: int = 16
    maximum_candidates: int = 48
    minimum_cap_cells: int = 3
    maximum_cell_spread_mm: float = 16.0
    minimum_height_mm: float = 8.0
    promotion_band_mm: float = 12.0
    top_band_mm: float = 8.0
    residual_limit_mm: float = 4.0
    minimum_inlier_fraction: float = 0.8
    minimum_span_fraction: float = 0.8
    minimum_curvature_per_mm: float = 0.0001
    maximum_curvature_per_mm: float = 0.05
    maximum_peak_offset_fraction: float = 0.5
    maximum_peak_distance_cells: float = 1.5
    maximum_center_error_mm: float = 4.0
    maximum_scale_disagreement_mm: float = 3.0
    top_quantile: float = 0.5

    def __post_init__(self):
        integers = {
            "minimum_unique_returns": 1,
            "minimum_fit_cells": 6,
            "maximum_candidates": 1,
            "minimum_cap_cells": 1,
        }
        for name, minimum in integers.items():
            if type(getattr(self, name)) not in (int,) or getattr(self, name) < minimum:
                raise ValueError(f"Invalid {name}")
        for name in self.__dataclass_fields__:
            if name in integers:
                continue
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            self.large_radius_mm <= self.small_radius_mm
            or self.maximum_curvature_per_mm <= self.minimum_curvature_per_mm
        ):
            raise ValueError("Invalid curvature scales")
        if any(
            getattr(self, name) > 1
            for name in (
                "minimum_inlier_fraction",
                "maximum_peak_offset_fraction",
                "top_quantile",
            )
        ):
            raise ValueError("Invalid fraction or quantile")


def observed_cells(prepared, p):
    unique = np.unique(np.column_stack((prepared["xy"], prepared["heights"])), axis=0)
    if not len(unique):
        return np.empty((0, 2)), np.empty(0)
    xy, height = unique[:, :2], unique[:, 2]
    _, membership, counts = np.unique(
        np.floor(xy / p.cell_mm), axis=0, return_inverse=True, return_counts=True
    )
    centers = np.column_stack(
        [np.bincount(membership, weights=axis) / counts for axis in xy.T]
    )
    ordered = height[np.lexsort((height, membership))]
    starts = np.r_[0, np.cumsum(counts)[:-1]]

    def quantile(q):
        positions = (counts - 1) * q
        low = np.floor(positions).astype(int)
        high = np.ceil(positions).astype(int)
        return (
            ordered[starts + low] * (high - positions)
            + ordered[starts + high] * (positions - low)
            + (high == low) * ordered[starts + low]
        )

    low, middle, high = [quantile(q) for q in (0.1, 0.5, 0.9)]
    keep = (
        (counts >= p.minimum_unique_returns)
        & (high - low <= p.maximum_cell_spread_mm)
        & (middle >= p.minimum_height_mm)
    )
    return centers[keep], middle[keep]


def fit_cap(centers, heights, index, radius, tree, p):
    rows = np.asarray(
        tree.query_ball_point(centers[index], radius, workers=1), dtype=np.intp
    )
    if len(rows) < p.minimum_fit_cells:
        return None, "too_few_cells"
    xy = (centers[rows] - centers[index]) / radius
    z = heights[rows] - heights[index]
    if np.min(np.ptp(xy, axis=0)) < p.minimum_span_fraction:
        return None, "narrow_support"
    x, y = xy.T
    design = np.column_stack((np.ones(len(rows)), x, y, x * x, x * y, y * y))
    inliers = np.ones(len(rows), bool)
    stable = False
    for _ in range(5):
        if np.count_nonzero(inliers) < p.minimum_fit_cells:
            return None, "too_few_inliers"
        coefficients, _, rank, singular = np.linalg.lstsq(
            design[inliers], z[inliers], rcond=None
        )
        if rank != 6 or singular[-1] <= singular[0] * 1e-6:
            return None, "ill_conditioned"
        residual = np.abs(design @ coefficients - z)
        updated = residual <= p.residual_limit_mm
        if np.array_equal(updated, inliers):
            stable = True
            break
        inliers = updated
    if not stable:
        return None, "unstable_fit_support"
    if (
        np.mean(inliers) < p.minimum_inlier_fraction
        or np.count_nonzero(inliers) < p.minimum_fit_cells
    ):
        return None, "incoherent_surface"
    # Only the final model-consistent cells may authorize 2D support. The
    # oriented short side also rejects diagonal strips with large X/Y spans.
    inlier_xy = xy[inliers]
    if min(cv2.minAreaRect(inlier_xy.astype(np.float32))[1]) < p.minimum_span_fraction:
        return None, "narrow_inlier_support"
    a, b, c, d, e, f = coefficients
    hessian = np.array([[2 * d, e], [e, 2 * f]])
    curvature = np.linalg.eigvalsh(hessian) / radius**2
    if (
        curvature[-1] >= -p.minimum_curvature_per_mm
        or curvature[0] <= -p.maximum_curvature_per_mm
    ):
        return None, "not_a_supported_cap"
    peak = -np.linalg.solve(hessian, np.array([b, c]))
    if np.linalg.norm(peak) > p.maximum_peak_offset_fraction:
        return None, "peak_outside_local_support"
    hull = cv2.convexHull(inlier_xy.astype(np.float32))
    if cv2.pointPolygonTest(hull, tuple(map(float, peak)), False) < 0:
        return None, "peak_outside_observed_hull"
    if (
        np.min(np.linalg.norm(inlier_xy - peak, axis=1)) * radius
        > p.maximum_peak_distance_cells * p.cell_mm
    ):
        return None, "unobserved_peak_neighborhood"
    if abs(a) > p.maximum_center_error_mm:
        return None, "observed_center_inconsistent"
    return dict(
        observed_height_mm=float(heights[index]),
        center_fit_height_mm=float(heights[index] + a),
        curvature_per_mm=curvature.tolist(),
        inlier_fraction=float(np.mean(residual <= p.residual_limit_mm)),
    ), None


def observed_curvature_witness(prepared, baseline, **parameters):
    p = CurvatureParameters(**parameters)
    centers, heights = observed_cells(prepared, p)
    if len(centers) < p.minimum_fit_cells:
        return baseline, dict(reason="insufficient_observed_surface", accepted_cells=0)
    tree = cKDTree(centers)
    threshold = (
        p.minimum_height_mm if baseline is None else baseline + p.promotion_band_mm
    )
    candidates = np.flatnonzero(heights >= threshold)
    candidates = candidates[
        np.argsort(-heights[candidates], kind="stable")[: p.maximum_candidates]
    ]
    accepted, failures = [], {}
    for index in candidates:
        fits = []
        for radius in (p.small_radius_mm, p.large_radius_mm):
            fit, reason = fit_cap(centers, heights, index, radius, tree, p)
            if fit is None:
                failures[reason] = failures.get(reason, 0) + 1
                break
            fits.append(fit)
        if len(fits) == 2:
            if (
                abs(fits[0]["center_fit_height_mm"] - fits[1]["center_fit_height_mm"])
                > p.maximum_scale_disagreement_mm
            ):
                failures["scale_disagreement"] = (
                    failures.get("scale_disagreement", 0) + 1
                )
            else:
                accepted.append(float(heights[index]))
    trace: dict = dict(
        reason="control_retained",
        candidate_cells=len(candidates),
        accepted_cells=len(accepted),
        failures=failures,
        observed_cell_height_bounds_mm=[float(heights.min()), float(heights.max())],
    )
    if len(accepted) >= p.minimum_cap_cells:
        accepted = np.asarray(accepted)
        top = accepted[accepted >= accepted.max() - p.top_band_mm]
        if len(top) >= p.minimum_cap_cells:
            candidate = float(np.quantile(top, p.top_quantile))
            if baseline is None or candidate > baseline:
                trace.update(reason="observed_cap_cells", output_height_mm=candidate)
                return candidate, trace
    return baseline, trace
