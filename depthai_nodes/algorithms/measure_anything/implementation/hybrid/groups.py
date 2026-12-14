"""Lexicographically ordered voxel reductions for both spatial radii."""

from math import prod
from typing import Any, cast

import cv2
import numpy as np
from scipy.ndimage import correlate
from scipy.spatial import cKDTree

from ..segmentation import MAX_SPATIAL_GRAPH_EDGES, plane_basis
from .connectivity import contracted, labels


def split_cores(original, scene, proposals):
    """Keep the original height test, grid, label order and row identities."""
    p = original.p
    if p.core_assignment != "elevated_only" or p.core_height_fraction <= 0:
        return original.split_cores(scene, proposals)
    u, v, n = plane_basis(scene.plane)
    basis = np.column_stack((u, v))
    radius = p.closing_cells
    square = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    result = []
    for rows in proposals:
        if len(rows) < 2 * p.minimum_points:
            result.append(rows)
            continue
        xyz = np.take(scene.cloud.xyz_mm, rows, axis=0)
        height = xyz @ n + scene.plane.offset_mm
        threshold = max(
            p.elevation_mm, float(np.quantile(height, 0.9)) * p.core_height_fraction
        )
        keep = np.flatnonzero(height > threshold)
        if len(keep) < 2 * p.minimum_points:
            result.append(rows)
            continue
        # Preserve the shape of the matrix product even at grid ties.
        xy = np.take(xyz, keep, axis=0) @ basis
        x, y = np.floor(xy / p.grid_mm).astype(np.int64).T
        x -= x.min()
        y -= y.min()
        w, h = int(x.max()) + 1, int(y.max()) + 1
        if w * h > 25_000_000:
            result.append(rows)
            continue
        mask = np.zeros((h, w), np.uint8)
        mask[y, x] = 1
        if radius:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, square)
        count, raster, stats, _ = cv2.connectedComponentsWithStats(mask, cast(Any, 8))
        if count <= 2:
            result.append(rows)
            continue
        membership = raster[y, x]
        population = np.bincount(membership, minlength=count)
        cores = np.flatnonzero(
            (population >= p.minimum_points)
            & (stats[:, cv2.CC_STAT_AREA] >= p.minimum_cells)
        )
        cores = cores[cores != 0]
        if len(cores) < 2:
            result.append(rows)
        else:
            # Only sort for a real split. The stable order inside each
            # label is the original point order, including duplicated XYZ.
            order = np.argsort(membership, kind="stable")
            ends = np.cumsum(population)
            for label in cores:
                indices = order[ends[label - 1] : ends[label]]
                result.append(rows[keep[indices]])
    return result


def compact_ids(key, volume):
    """Rank packed keys by occupied 64-cell blocks and then by occupied cells."""
    limit = min(1_000_000, 8 * len(key))
    if volume > limit:
        blocks = (volume + 63) // 64
        if blocks > limit:
            return None
        prefix = key >> 6
        used = np.zeros(blocks, bool)
        used[prefix] = True
        active = np.flatnonzero(used)
        volume = len(active) * 64
        if volume > limit:
            return None
        # Remove only empty blocks. The occupied cells retain their exact
        # lexicographic order and distances within each block.
        offset = np.empty(blocks, np.int32)
        offset[active] = (np.arange(len(active)) - active) * 64
        key = key + offset[prefix]
    used = np.zeros(volume, bool)
    used[key] = True
    active = np.flatnonzero(used)
    rank = np.empty(volume, np.int32)
    rank[active] = np.arange(len(active))
    inverse = rank[key].astype(np.intp)
    return inverse, np.bincount(inverse)


def group_ids(cells):
    """Match np.unique(axis=0) ordering without sorting structured records."""
    # Reduce each strided coordinate separately. A row-wise reduction
    # and a full N x D shifted copy dominate the cost on large clouds.
    axes = cells.astype(np.int64, copy=False).T
    low = tuple(int(axis.min()) for axis in axes)
    shape = tuple(int(axis.max()) - start + 1 for axis, start in zip(axes, low))
    if prod(shape) > np.iinfo(np.intp).max:
        return np.unique(cells, axis=0, return_inverse=True, return_counts=True)[1:]
    # C-order ravel. Every intermediate is in [0, prod(shape) - 1].
    key = axes[0] - low[0]
    for axis, start, size in zip(axes[1:], low[1:], shape[1:], strict=True):
        key *= size
        key += axis - start
    if len(cells) >= 4096:
        result = compact_ids(key, prod(shape))
        if result is not None:
            return result
    return np.unique(key, return_inverse=True, return_counts=True)[1:]


def centroids(points, inverse, counts):
    return np.column_stack([np.bincount(inverse, weights=c) / counts for c in points.T])


def edge_budget_proven(centers, radius):
    """Bound the graph before materializing edges, or request the exact count.

    Bins are 25% wider than the radius. Under the coordinate guard, even with float64
    rounding a neighboring pair can be at most one bin apart on each axis. Count all
    pairs in those 27 bins, including far pairs. Only skip the expensive tree count when
    the bound proves safety.
    """
    n = len(centers)
    if n * (n - 1) // 2 <= MAX_SPATIAL_GRAPH_EDGES:
        return True
    if n > 10_000_000 or not 1e-6 <= radius <= 1e6:
        return False
    scaled = centers / (radius * 1.25)
    if not np.all(np.abs(scaled) < 1e9):
        return False
    bins = np.floor(scaled).astype(np.int64)
    bins -= bins.min(axis=0)
    shape = tuple(map(int, bins.max(axis=0) + 1))
    volume = prod(shape)
    if volume > 1_000_000:
        return False
    keys = np.ravel_multi_index(bins.T, shape)
    counts = np.bincount(keys, minlength=volume).reshape(shape)
    adjacent = correlate(counts, np.ones((3, 3, 3)), mode="constant")
    # Directed counts include self. All sums fit exactly in int64 and float64.
    return (
        int(np.sum(counts * adjacent, dtype=np.int64)) - n
        <= 2 * MAX_SPATIAL_GRAPH_EDGES
    )


def elevated(xyz, plane, p):
    heights = xyz @ np.asarray(plane.normal) + plane.offset_mm
    keep = heights > p.elevation_mm
    if p.maximum_height_mm is not None:
        keep &= heights < p.maximum_height_mm
    return keep


def qualifying_groups(membership, sizes, p):
    """Emit original row positions by label, scanning only for small label sets."""
    population = np.bincount(membership, minlength=len(sizes))
    labels = np.flatnonzero(
        (population >= p.minimum_points) & (sizes >= p.minimum_cells)
    )
    if len(labels) <= 12:
        for label in labels:
            yield label, np.flatnonzero(membership == label)
    else:
        order = np.argsort(membership, kind="stable")
        ends = np.cumsum(population)
        for label in labels:
            yield label, order[ends[label] - population[label] : ends[label]]


def spatial(xyz, plane, p, radius, unsplittable=None, *, seeds_only=False):
    """Return original row indices and occupied voxel counts in component order."""
    rows = np.flatnonzero(elevated(xyz, plane, p))
    if len(rows) < p.minimum_points:
        return [], None
    points = np.take(xyz, rows, axis=0)
    cells = np.floor(points / p.spatial_voxel_mm).astype(np.int64)
    inverse, counts = group_ids(cells)
    n = len(counts)
    if n < p.minimum_cells:
        return [], None
    centers = centroids(points, inverse, counts)
    both = contracted(
        centers,
        p.spatial_voxel_mm,
        p.partition_radius_mm,
        radius,
        MAX_SPATIAL_GRAPH_EDGES,
    )
    largest = None
    if both is None:
        tree = cKDTree(centers)
        if not edge_budget_proven(centers, radius):
            if (
                int(tree.count_neighbors(tree, radius)) - n
            ) // 2 > MAX_SPATIAL_GRAPH_EDGES:
                raise ValueError("Spatial neighborhood exceeds workspace edge limit")
        groups = labels(n, tree.query_pairs(radius, output_type="ndarray"))
    else:
        groups, fine = both
        if unsplittable is not None:
            largest = np.zeros(groups.max() + 1, np.int64)
            np.maximum.at(largest, groups, np.bincount(fine)[fine])
    sizes = np.bincount(groups)
    if seeds_only and n - sizes.max() < p.partition_minimum_child_fraction * n:
        # Even if the largest component fails a later filter, all others
        # combined are too small. The full parent occupies at least n voxels.
        return [], n if len(rows) == len(xyz) else None
    membership = groups[inverse]
    basis = np.column_stack(plane_basis(plane)[:2])
    components = []
    for component, group in qualifying_groups(membership, sizes, p):
        count = sizes[component]
        parcel = np.take(points, group, axis=0)
        u, v = (parcel @ basis).T
        if np.minimum(np.ptp(u), np.ptp(v)) >= p.minimum_span_mm:
            parent = rows[group].astype(np.int32)
            components.append((parent, count))
            # A second seed cannot reach the original population gate. Only
            # reuse the proof for this exact parent, with an unchanged height
            # gate after gathering points. Core splitting invalidates it.
            if (
                largest is not None
                and count - largest[component]
                < p.partition_minimum_child_fraction * count
                and elevated(parcel, plane, p).all()
            ):
                cast(dict, unsplittable)[id(parent)] = parent
    # All rows of a partition parent have already passed the same height gate.
    return components, n if len(rows) == len(xyz) else None


def children(xyz, plane, parent, p):
    """Compute one common child proposal for the complete and partial rules."""
    if len(parent) < 2 * p.minimum_points:
        return None
    points = xyz.take(parent, axis=0)
    seeds, occupied = spatial(points, plane, p, p.partition_radius_mm, seeds_only=True)
    if len(seeds) < 2:
        return None
    if occupied is None:
        cells = np.floor(points / p.spatial_voxel_mm).astype(np.int64)
        occupied = len(group_ids(cells)[1])
    seeds = [
        rows
        for rows, size in seeds
        if size >= p.partition_minimum_child_fraction * occupied
    ]
    if len(seeds) < 2 or sum(map(len, seeds)) < p.partition_minimum_seed_coverage * len(
        parent
    ):
        return None
    indices = np.concatenate(seeds)
    groups = np.repeat(np.arange(len(seeds), dtype=np.int32), list(map(len, seeds)))
    selected = points[indices]
    cells = np.column_stack(
        (groups, np.floor(selected / p.spatial_voxel_mm).astype(np.int64))
    )
    inverse, counts = group_ids(cells)
    centers = centroids(selected, inverse, counts)
    owner = np.empty(len(counts), np.int32)
    owner[inverse] = groups
    assignment = np.empty(len(parent), np.int32)
    assignment[indices] = groups
    remaining = np.ones(len(parent), bool)
    remaining[indices] = False
    if remaining.any():
        _, nearest = cKDTree(centers).query(points[remaining], workers=1)
        assignment[remaining] = owner[nearest]
    return [parent[assignment == i] for i in range(len(seeds))]
