"""Frozen A footprint and D height with bounded orientation and column reductions."""
from typing import cast

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..callbacks import Cuboid
from ..refinement import geometry
from ..segmentation import plane_basis
from ..shape.height import HeightParameters, column_height
from .groups import group_ids


def envelope(points, quantile):
    if len(points) < 3:
        return None
    hull = cv2.convexHull(np.asarray(points, np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 7))
    # Keep scalar trig, float32 angles, and each N x 2 by 2 x 2 multiplication.
    # np.matmul broadcasts over orientations. Preserve first-minimum ties.
    batch = max(1, min(32, 262144 // len(points)))
    best = None
    for start in range(0, len(angles), batch):
        axes = np.array([[np.cos(a), np.sin(a)] for a in angles[start : start + batch]])
        perpendicular = np.column_stack((-axes[:, 1], axes[:, 0]))
        rotations = np.stack((axes, perpendicular), axis=2)
        rotated = points @ rotations
        # Partition contiguous projection vectors in a disposable buffer.
        values = np.ascontiguousarray(rotated.swapaxes(1, 2))
        low, high = np.quantile(
            values, [quantile, 1 - quantile], axis=-1, overwrite_input=True
        )
        areas = (high - low).prod(axis=1)
        i = np.argmin(areas)
        if best is None or areas[i] < best[0]:
            best = (areas[i], axes[i], perpendicular[i], low[i], high[i])
    _, a, b, low, high = cast(tuple, best)
    sides = high - low
    if np.min(sides) <= 1e-6:
        return None
    center = (a * (low[0] + high[0]) + b * (low[1] + high[1])) / 2
    if sides[0] < sides[1]:
        a = b
        sides = sides[::-1]
    return center, a, sides


def column_medians(observed):
    values = observed["heights"]
    above = values >= observed["minimum_height"]
    if not above.any():
        return np.empty(0)
    cells = np.floor(observed["xy"][above] / observed["voxel"])
    if not np.all(np.abs(cells) < 2**62):
        return None
    values = values[above]
    membership, counts = group_ids(cells.astype(np.int64))
    ordered = values[np.lexsort((values, membership))]
    end = np.cumsum(counts)
    # The frozen quantile interpolates with separate weighted terms.
    upper = end - 1 - (counts - 1) // 2
    lower = end - 1 - counts // 2
    fraction = (upper - lower) * 0.5
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def supported(centers, radius, minimum):
    """Prove support from nearby rows, never reject from a partial neighborhood."""
    keep = np.zeros(len(centers), bool)
    if 1 <= radius <= 1000 and 1 <= minimum <= 4 and np.all(np.abs(centers) <= 1e6):
        # Voxel centroids are in lexicographic order. The four neighboring
        # rows are distinct sites, though not necessarily the nearest ones.
        # As in the graph search, keep well away from binary64 radius ties.
        count = np.zeros(len(centers), np.uint8)
        for offset in (1, 2):
            gap = centers[offset:] - centers[:-offset]
            close = np.einsum("ij,ij->i", gap, gap) < (radius - 1e-5) ** 2
            count[offset:] += close
            count[:-offset] += close
        keep = count >= minimum
    if not keep.all():
        # Same tree, full centroid population, original query radius.
        rest = ~keep
        counts = cKDTree(centers).query_ball_point(
            centers[rest], radius, return_length=True, workers=1
        )
        keep[rest] = counts - 1 >= minimum
    return keep


def prepare_height(xyz, plane, height):
    """Preserve D's centroid accumulation, tangent frame and both height reductions."""
    centers, membership = geometry._voxel_centroids(xyz, height.voxel_mm)
    keep = supported(centers, height.radius_mm, height.minimum_neighbors)
    normal = np.asarray(plane.normal)
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    axes = np.stack((tangent, np.cross(normal, tangent)))
    xy, heights, _ = geometry.ops.supported_footprint(
        xyz, membership, keep, axes, normal, plane.offset_mm
    )
    points = xyz[keep[membership]]
    raw = points.astype(float) @ normal + plane.offset_mm
    return dict(
        xyz=points,
        xy=xy,
        heights=heights,
        raw_height=raw,
        normal=normal,
        offset=plane.offset_mm,
        voxel=height.voxel_mm,
        radius=height.radius_mm,
        minimum_height=height.minimum_height_mm,
        maxima={},
    )


def measurement(p, params):
    """Specialize only the v008 branch.

    The footprint-only height is overwritten.
    """
    height = HeightParameters(**params["height"])
    if (
        p.measurement_mode != "raw_quantile"
        or p.measurement_neighbors
        or params["footprint"]
        or height.independent_upper_support
        or height.point_quantile != 0.5
    ):
        raise ValueError("Expected the frozen footprint and median column policy")

    def measure(parcel, plane):
        xyz = parcel.xyz_mm
        if len(xyz) < 3:
            return None
        u, v, n = plane_basis(plane)
        xy = xyz @ np.column_stack((u, v))
        cells = np.floor(xy / p.grid_mm).astype(np.int64)
        membership, counts = group_ids(cells)
        fit = envelope(xy[counts[membership] >= 2], p.extent_quantile)
        if fit is None:
            return None
        center, axis, sides = fit
        base = u * center[0] + v * center[1] - n * plane.offset_mm
        direction = u * axis[0] + v * axis[1]
        observed: dict = prepare_height(xyz, plane, height)
        medians = column_medians(observed)
        if medians is not None:
            observed["maxima"][(height.point_quantile, height.voxel_mm)] = medians
        value = column_height(
            observed,
            point_quantile=height.point_quantile,
            cell_quantile=height.cell_quantile,
            window=height.window_mm,
            witness_ratio=height.witness_ratio,
            band=height.band_mm,
            witness_span=height.witness_span_mm,
            minimum_cells=height.minimum_cells,
        )
        return Cuboid(
            tuple(base), tuple(direction), float(sides[0]), float(sides[1]), value
        )

    return measure
