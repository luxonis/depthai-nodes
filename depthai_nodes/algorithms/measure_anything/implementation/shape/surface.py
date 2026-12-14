"""Experimental upper-height support from locally observed object surfaces.

These local object-surface fits do not replace the supplied support plane. Each height
is bounded by the observations in its neighborhood. The method is a TRAIN hypothesis and
is not enabled by either published control configuration.
"""

import numpy as np
from scipy.spatial import cKDTree

from ..refinement import geometry
from ..refinement.measurement import _has_observed_span


def _surface_statistics(prepared, cell):
    cache = prepared.setdefault("surface_statistics", {})
    if cell in cache:
        return cache[cell]
    xyz = prepared["xyz"].astype(float)
    # This origin is unchanged by repeated observations of existing points.
    origin = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    centered = xyz - origin
    centers, membership = geometry._voxel_centroids(centered, cell)
    counts = np.bincount(membership, minlength=len(centers))
    moments = np.empty((len(centers), 3, 3), float)
    for row in range(3):
        for column in range(row, 3):
            value = (
                np.bincount(
                    membership,
                    weights=centered[:, row] * centered[:, column],
                    minlength=len(centers),
                )
                / counts
            )
            moments[:, row, column] = value
            moments[:, column, row] = value
    heights = prepared["raw_height"]
    # Pick a real highest return per occupied cell, with a coordinate tie-break
    # independent of incoming point order. References never select these rows.
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0], -heights, membership))
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    highest_rows = order[starts]
    lows = np.full(len(centers), np.inf)
    highs = np.full(len(centers), -np.inf)
    np.minimum.at(lows, membership, heights)
    np.maximum.at(highs, membership, heights)
    value = dict(
        origin=origin,
        centers=centers,
        tree=cKDTree(centers),
        counts=counts,
        moments=moments,
        highest_points=centered[highest_rows],
        lows=lows,
        highs=highs,
    )
    cache[cell] = value
    return value


def observed_surface_witness(
    prepared,
    baseline,
    *,
    cell=8.0,
    radius=32.0,
    minimum_surface_cells=6,
    maximum_surface_ratio=0.2,
    weighting="capped_points",
    promotion_band=12.0,
    support_radius=24.0,
    minimum_upper_cells=3,
    minimum_span=8.0,
    top_band=12.0,
    quantile=0.5,
):
    """Denoise upper returns against their full local observed neighborhood.

    Independent cells establish geometric support. Within that neighborhood, raw counts
    or equal cell weights define an explicitly tested noise fit. No absent extent is
    completed, and no existing numeric height is withheld.
    """
    if weighting not in {"points", "cells", "capped_points"}:
        raise ValueError("Unknown local surface weighting")
    if len(prepared["xyz"]) < 3:
        return baseline, dict(reason="insufficient_observations")
    statistics: dict = _surface_statistics(prepared, cell)
    centers = statistics["centers"]
    normal = prepared["normal"]
    offset = prepared["offset"]
    threshold = (
        baseline + promotion_band
        if baseline is not None
        else prepared["minimum_height"]
    )
    candidates = np.flatnonzero(statistics["highs"] > threshold)
    positions, estimates, ratios = [], [], []
    for index in candidates:
        rows = np.asarray(
            statistics["tree"].query_ball_point(centers[index], radius, workers=1),
            dtype=np.intp,
        )
        if len(rows) < minimum_surface_cells:
            continue
        if weighting == "points":
            weights = statistics["counts"][rows].astype(float)
        elif weighting == "capped_points":
            weights = statistics["counts"][rows].astype(float)
            weights = np.minimum(weights, np.median(weights))
        elif weighting == "cells":
            weights = np.ones(len(rows), float)
        else:
            raise ValueError("Unknown local surface weighting")
        weights /= weights.sum()
        mean = weights @ centers[rows]
        second = np.einsum("i,ijk->jk", weights, statistics["moments"][rows])
        covariance = second - np.outer(mean, mean)
        values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        values = np.maximum(values, 0)
        denominator = values[1:].sum()
        if denominator <= 1e-9:
            continue
        ratio = float(values[0] / denominator)
        if ratio > maximum_surface_ratio:
            continue
        direction = vectors[:, 0]
        observed = statistics["highest_points"][index]
        projected = observed - ((observed - mean) @ direction) * direction
        height = float((projected + statistics["origin"]) @ normal + offset)
        # A local statistical projection cannot authorize height outside its
        # observed neighborhood, even for an oblique fitted object surface.
        height = float(
            np.clip(
                height, statistics["lows"][rows].min(), statistics["highs"][rows].max()
            )
        )
        ratios.append(ratio)
        if height > threshold:
            positions.append(centers[index])
            estimates.append(height)
    trace = dict(
        candidate_upper_cells=len(candidates),
        locally_supported_cells=len(ratios),
        higher_projected_cells=len(estimates),
        median_surface_ratio=float(np.median(ratios)) if ratios else None,
    )
    if len(estimates) < minimum_upper_cells:
        return baseline, dict(trace, reason="no_coherent_higher_observed_surface")
    positions = np.asarray(positions)
    estimates = np.asarray(estimates)
    tree = cKDTree(positions)
    supported = np.zeros(len(positions), bool)
    for index, position in enumerate(positions):
        rows = np.asarray(
            tree.query_ball_point(position, support_radius, workers=1), dtype=np.intp
        )
        rows = rows[np.abs(estimates[rows] - estimates[index]) <= top_band]
        if len(rows) >= minimum_upper_cells and _has_observed_span(
            positions[rows], minimum_span
        ):
            supported[index] = True
    if not np.any(supported):
        return baseline, dict(trace, reason="no_coherent_higher_observed_surface")
    values = estimates[supported]
    top = values[values >= values.max() - top_band]
    result = float(np.quantile(top, quantile))
    return result, dict(
        trace,
        reason="coherent_locally_observed_upper_surface",
        coherent_upper_cells=int(np.count_nonzero(supported)),
        baseline_height_mm=baseline,
        promotion_mm=result - baseline if baseline is not None else None,
    )
