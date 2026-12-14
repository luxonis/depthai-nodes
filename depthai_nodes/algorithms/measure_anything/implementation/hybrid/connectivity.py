"""Sparse radius connectivity with a complete search for inter-component edges."""
from math import prod
from typing import cast

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def labels(n, pairs):
    """Component IDs in order of the first vertex, preserving centroid order."""
    graph = coo_matrix(
        (np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    ).tocsr()
    return connected_components(graph, directed=False)[1]


def distances_squared(xyz, pairs):
    offsets = np.take(xyz, pairs[:, 0], axis=0) - np.take(xyz, pairs[:, 1], axis=0)
    return np.einsum("ij,ij->i", offsets, offsets)


def short_links(centers, voxel, radius):
    """Find a subset of safe edges.

    Sorting only affects the amount of later work.
    """
    n = len(centers)
    # contracted bounds |coordinate| at 1e6 and the voxel size below at 1.
    x, y, z = np.floor(centers / voxel).astype(np.int32).T
    for axis in (x, y, z):
        axis -= axis.min()
    w, h, d = int(x.max()) + 1, int(y.max()) + 1, int(z.max()) + 1
    orders: list[np.ndarray] = [np.arange(n, dtype=np.int32)]
    if w * h * d <= np.iinfo(np.int32).max:
        orders.extend(
            np.argsort(key, kind="stable")
            for key in ((y * d + z) * w + x, (z * w + x) * h + y)
        )

    # Each vertex has at most one successor per ordering. A self-loop
    # fills an unused slot without changing any connected component.
    degree = len(orders)
    targets = np.empty((n, degree), np.int32)
    for j, order in enumerate(orders):
        points = centers.take(order, axis=0) if j else centers
        delta = points[1:] - points[:-1]
        near = np.einsum("ij,ij->i", delta, delta) < (radius - 1e-5) ** 2
        targets[order[:-1], j] = np.where(near, order[1:], order[:-1])
        targets[order[-1], j] = order[-1]
    starts = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    graph = csr_matrix(
        (np.ones(n * degree, np.uint8), targets.ravel(), starts), shape=(n, n)
    )
    return connected_components(graph, directed=False)[1]


def boundary(centers, radius, groups, limit):
    """Find all vertices that could touch another group.

    Also bound all graph edges.
    """
    # A bin is strictly wider than the search radius. Padding by one empty
    # cell on every face makes all 13 unordered neighbor offsets valid.
    cells = np.floor(centers / (1.125 * radius)).astype(np.int64)
    cells -= cells.min(axis=0) - 1
    shape = tuple(int(axis.max()) + 2 for axis in cells.T)
    volume = prod(shape)
    if volume > 1_000_000:
        return None
    key = np.ravel_multi_index(cells.T, shape)
    counts = np.bincount(key, minlength=volume)
    occupied = np.flatnonzero(counts)
    offsets = [
        i * shape[1] * shape[2] + j * shape[2] + k
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) > (0, 0, 0)
    ]
    neighbors = occupied[:, None] + offsets
    sizes = counts[occupied]
    directed = sizes - 1 + 2 * counts[neighbors].sum(axis=1)
    bound = sizes @ directed
    if bound > 2 * limit:
        return None

    # Any representative ID works. A second pass flags all mixed bins.
    tag = np.full(volume, -1, np.int32)
    tag[key] = groups
    tag[key[tag[key] != groups]] = -2
    left = tag[occupied, None]
    right = tag[neighbors]
    conflicts = (right != -1) & ((left != right) | (left == -2))
    source, offset = np.nonzero(conflicts)
    selected = tag == -2
    selected[occupied[source]] = True
    selected[neighbors[source, offset]] = True
    chosen = selected[occupied]
    return selected[key], int(sizes[chosen] @ directed[chosen]) // 2


def bridges(points, groups, radius, upper):
    """Keep enough inter-component edges to decide connectivity at either radius."""
    links, lengths = [], []
    # Querying every pair inside a large component can dominate the cost,
    # even though its vertices are already connected at the smaller radius.
    # For every other site, the nearest vertex of this component witnesses
    # contact at *each* radius where any vertex could have done so.
    for _ in range(4):
        if len(points) < 1024:
            break
        sizes = np.bincount(groups)
        major = np.argmax(sizes)
        if 4 * sizes[major] < len(points):
            break
        selected = groups == major
        tree = cKDTree(points[selected])
        points, groups = points[~selected], groups[~selected]
        distance = tree.query(points, distance_upper_bound=radius + 1e-5, workers=1)[0]
        found = np.isfinite(distance)
        others = groups[found]
        links.append(np.column_stack((np.full_like(others, major), others)))
        lengths.append(np.square(cast(np.ndarray, distance)[found]))

    tree = cKDTree(points)
    if (
        upper > 500_000
        and len(points) > 1000
        and tree.count_neighbors(tree, radius + 1e-5) > 1_000_000 + len(points)
    ):
        return None
    pairs = tree.query_pairs(radius + 1e-5, output_type="ndarray")
    remaining = groups[pairs]
    external = remaining[:, 0] != remaining[:, 1]
    links.append(remaining[external])
    lengths.append(distances_squared(points, pairs[external]))
    if len(links) == 1:
        return links[0], lengths[0]
    return np.concatenate(links), np.concatenate(lengths)


def contracted(centers, voxel, fine_radius, radius, limit):
    """Return coarse and fine labels, or request the original full tree.

    First connect short edges valid at both radii. Any remaining connection must cross
    labels. Both its endpoints must be in the boundary set, because points farther than
    one bin apart cannot be neighbors.
    """
    if (
        not 512 <= len(centers) <= 100_000
        or not 1 <= fine_radius <= radius <= 1000
        or not 1 <= voxel <= 1000
        or not np.all(np.abs(centers) <= 1e6)
    ):
        return None
    initial = short_links(centers, voxel, fine_radius)
    region = boundary(centers, radius, initial, limit)
    if region is None:
        return None
    selected, upper = region
    # Reducing the tree changes the traversal. Over-query and fall back
    # to the original tree on any ambiguous inter-group distance. The
    # guard is in mm, far above binary64 rounding on the bounded domain.
    result = bridges(centers[selected], initial[selected], radius, upper)
    if result is None:
        return None
    links, distances = result
    if np.any(distances >= (radius - 1e-5) ** 2) or np.any(
        (distances >= (fine_radius - 1e-5) ** 2)
        & (distances <= (fine_radius + 1e-5) ** 2)
    ):
        return None
    n = int(initial.max()) + 1
    coarse = labels(n, links)[initial]
    if fine_radius == radius:
        return coarse, coarse
    fine = labels(n, links[distances < fine_radius**2])[initial]
    return coarse, fine
