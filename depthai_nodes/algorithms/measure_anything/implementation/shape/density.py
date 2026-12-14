"""Experimental footprint quantiles with equal occupied-cell mass.

All coordinates come from observed original returns. Exact duplicates cannot add support
or change spatial weights. This module does not change detection, supply missing
surfaces, estimate the support plane, or compute an output height.
"""

import math
from dataclasses import dataclass
from numbers import Real
from typing import cast

import cv2
import numpy as np

from ..callbacks import Cuboid
from ..segmentation import plane_basis


@dataclass(frozen=True)
class DensityParameters:
    support_cell_mm: float = 5.0
    density_cell_mm: float = 8.0
    minimum_unique_returns: int = 2
    quantile: float = 0.005
    density_space: str = "plane"

    def __post_init__(self):
        for name in ("support_cell_mm", "density_cell_mm"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            type(self.minimum_unique_returns) not in (int,)
            or self.minimum_unique_returns < 1
        ):
            raise ValueError("minimum_unique_returns must be a positive integer")
        if (
            isinstance(self.quantile, bool)
            or not isinstance(self.quantile, Real)
            or not math.isfinite(self.quantile)
            or not 0 <= self.quantile < 0.5
        ):
            raise ValueError("quantile must be in [0,.5)")
        if self.density_space not in {"plane", "scene", "returns"}:
            raise ValueError("density_space must be plane, scene or returns")


def weighted_observed_quantile(values, weights, quantiles):
    """Inverse empirical CDF: each result is an actually observed coordinate."""
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    unique = values[starts]
    mass = np.add.reduceat(weights, starts)
    cumulative = np.cumsum(mass)
    positions = np.searchsorted(
        cumulative, np.asarray(quantiles) * cumulative[-1], side="left"
    )
    return unique[np.clip(positions, 0, len(unique) - 1)]


class DensityFootprint:
    def __init__(self, parameters):
        self.p = DensityParameters(**parameters)

    def __call__(self, parcel, plane):
        p = self.p
        xyz = np.unique(parcel.xyz_mm, axis=0)
        if len(xyz) < 3:
            return None
        u, v, n = plane_basis(plane)
        basis = np.column_stack((u, v))
        xy = xyz @ basis
        _, membership, counts = np.unique(
            np.floor(xy / p.support_cell_mm),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        keep = counts[membership] >= p.minimum_unique_returns
        xy, xyz = xy[keep], xyz[keep]
        if len(xy) < 3:
            return None
        if p.density_space == "returns":
            # Unweighted empirical-CDF control separates quantile definition
            # from the experimental spatial weighting after deduplication.
            weights = np.ones(len(xy))
        else:
            locations = xy if p.density_space == "plane" else xyz
            _, membership, counts = np.unique(
                np.floor(locations / p.density_cell_mm),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            weights = 1.0 / counts[membership]
        hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2)
        if len(hull) < 3:
            return None
        edges = np.roll(hull, -1, axis=0) - hull
        angles = np.unique(
            np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 7)
        )
        best = None
        for angle in angles:
            axis = np.array([np.cos(angle), np.sin(angle)])
            other = np.array([-axis[1], axis[0]])
            rotated = xy @ np.column_stack((axis, other))
            bounds = np.array(
                [
                    weighted_observed_quantile(
                        rotated[:, dimension], weights, [p.quantile, 1 - p.quantile]
                    )
                    for dimension in range(2)
                ]
            )
            low, high = bounds[:, 0], bounds[:, 1]
            sides = high - low
            area = float(np.prod(sides))
            if best is None or area < best[0]:
                best = (area, axis, other, low, high)
        _, axis, other, low, high = cast(tuple, best)
        sides = high - low
        if np.min(sides) <= 1e-6:
            return None
        center = (axis * (low[0] + high[0]) + other * (low[1] + high[1])) / 2
        if sides[0] < sides[1]:
            axis = other
            sides = sides[::-1]
        base = basis @ center - n * plane.offset_mm
        return Cuboid(
            tuple(base), tuple(basis @ axis), float(sides[0]), float(sides[1]), None
        )
