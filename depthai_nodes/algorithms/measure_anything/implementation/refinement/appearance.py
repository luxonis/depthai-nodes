"""Per-view evidence that an observed part continues to an image boundary."""

from typing import Any, cast

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..callbacks import project_points


def frame_connected_appearance(
    scene,
    view,
    *,
    cell_px=6,
    plane_band_mm=10.0,
    depth_band_mm=2.0,
    color_distance=20.0,
    min_background_fraction=0.05,
    material_step=15.0,
    exclude_observed_plane=True,
    min_plane_coverage_fraction=0.25,
):
    height, width = view.image.shape[:2]
    shape = ((height + cell_px - 1) // cell_px, (width + cell_px - 1) // cell_px)
    xyz = scene.cloud.xyz_mm
    # Background evidence needs image-grid coverage, not every dense cloud row.
    xyz = xyz[:: max(1, len(xyz) // 500_000)]
    projected = project_points(xyz, view)
    valid = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 2] > 0)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    rows = np.flatnonzero(valid)
    if not len(rows):
        return None
    cells = np.floor(projected[rows, :2] / cell_px).astype(np.int32)
    keys = cells[:, 1] * shape[1] + cells[:, 0]
    nearest = np.full(np.prod(shape), np.inf)
    np.minimum.at(nearest, keys, projected[rows, 2])
    heights = xyz[rows] @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
    visible_plane = (np.abs(heights) <= plane_band_mm) & (
        projected[rows, 2] <= nearest[keys] + depth_band_mm
    )
    on_plane = np.zeros(np.prod(shape), bool)
    on_plane[keys[visible_plane]] = True
    # Sparse plane evidence cannot distinguish an unobserved floor pattern
    # from material continuation reliably. Leave that view to the established
    # depth/boundary checks instead of asserting clipping from appearance.
    if np.mean(on_plane) < min_plane_coverage_fraction:
        return None
    image = cv2.resize(view.image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    samples = lab.reshape(-1, 3)[on_plane]
    if len(samples) < 100:
        return None
    samples = samples[:: max(1, len(samples) // 10000)].copy()
    cv2.setRNGSeed(0)
    _, membership, centers = cv2.kmeans(
        samples,
        3,
        cast(Any, None),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1),
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(membership.ravel(), minlength=3)
    centers = centers[counts >= min_background_fraction * len(samples)]
    distance = np.sqrt(
        np.min(
            np.sum((lab[:, :, None, :] - centers[None, None, :, :]) ** 2, axis=3),
            axis=2,
        )
    )
    foreground = cv2.medianBlur((distance >= color_distance).astype(np.uint8), 3)
    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    if exclude_observed_plane:
        foreground[on_plane.reshape(shape)] = 0
    # Different foreground materials must not become one continuation merely
    # because they touch (for example a brown object and a black floor stripe).
    nodes = np.arange(np.prod(shape)).reshape(shape)
    graph_rows, graph_columns = [], []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        left = (slice(0, shape[0] - dy), slice(max(0, -dx), shape[1] - max(0, dx)))
        right = (slice(dy, shape[0]), slice(max(0, dx), shape[1] - max(0, -dx)))
        similar = np.linalg.norm(lab[left] - lab[right], axis=2) <= material_step
        linked = (foreground[left] != 0) & (foreground[right] != 0) & similar
        graph_rows.append(nodes[left][linked])
        graph_columns.append(nodes[right][linked])
    rows = np.concatenate(graph_rows)
    columns = np.concatenate(graph_columns)
    graph = coo_matrix(
        (np.ones(len(rows), bool), (rows, columns)), shape=(nodes.size, nodes.size)
    )
    _, labels = connected_components(graph, directed=False)
    labels = labels.reshape(shape)
    border_nodes = np.r_[nodes[0], nodes[-1], nodes[:, 0], nodes[:, -1]]
    border_nodes = border_nodes[foreground.ravel()[border_nodes] != 0]
    border_labels = np.unique(labels.ravel()[border_nodes])
    return ((foreground != 0) & np.isin(labels, border_labels)).astype(np.float32)
