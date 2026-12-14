"""Image-grid foreground connectivity using the supplied support plane.

Spatial filtering is performed on observed heights, never on labels or object identity.
Returned segments always index original, unmodified scene points.
"""

from typing import Any, cast

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter
from scipy.stats import binned_statistic

from ..callbacks import Scene, Segment, project_points


def image_height_proposals(
    scene: Scene,
    *,
    foreground_min_height_mm: float,
    foreground_max_height_mm: float | None,
    cell_px: int = 4,
    median_size: int = 5,
    close_radius: int = 2,
    fill_distance_cells: float = 2.0,
    min_component_cells: int = 24,
    min_points: int = 40,
    plane_color_distance: float = 0.0,
    plane_color_band_mm: float = 10.0,
    color_clusters: int = 3,
    depth_band_mm: float | None = None,
    depth_reference_quantile: float = 0.0,
    min_background_fraction: float = 0.0,
    view_role: str = "color",
) -> list[Segment]:
    if type(cell_px) not in (int,) or cell_px < 1:
        raise ValueError("cell_px must be a positive integer")
    if type(median_size) not in (int,) or median_size < 1 or median_size % 2 != 1:
        raise ValueError("median_size must be a positive odd integer")
    if type(close_radius) not in (int,) or close_radius < 0:
        raise ValueError("close_radius must be a nonnegative integer")
    if (
        not np.isfinite(depth_reference_quantile)
        or not 0 <= depth_reference_quantile <= 0.5
    ):
        raise ValueError("depth_reference_quantile must be in [0, 0.5]")
    if depth_reference_quantile and depth_band_mm is None:
        raise ValueError("A robust depth reference requires a finite depth band")
    if view_role not in {"color", "left", "right"}:
        raise ValueError("view_role must be color, left or right")
    view = next((v for v in scene.views if v.role == view_role), None)
    if view is None or not len(scene.cloud.xyz_mm):
        return []
    xyz = scene.cloud.xyz_mm
    heights = xyz @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
    projected = project_points(xyz, view)
    image_h, image_w = view.image.shape[:2]
    valid = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 2] > 0)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < image_w)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < image_h)
    )
    rows = np.flatnonzero(valid).astype(np.int32)
    if not len(rows):
        return []
    width = (image_w + cell_px - 1) // cell_px
    height = (image_h + cell_px - 1) // cell_px
    cells = np.floor(projected[rows, :2] / cell_px).astype(np.int32)
    keys = cells[:, 1] * width + cells[:, 0]
    raster_rows = np.arange(len(rows))
    if depth_band_mm is not None:
        if not depth_band_mm > 0:
            raise ValueError("depth_band_mm must be positive")
        nearest_depth = np.full(height * width, np.inf)
        if depth_reference_quantile:
            depth_cells, depth_inverse, counts = np.unique(
                keys, return_inverse=True, return_counts=True
            )
            ordered_depth = projected[rows, 2][
                np.lexsort((projected[rows, 2], depth_inverse))
            ]
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            position = depth_reference_quantile * (counts - 1)
            lower = np.floor(position).astype(np.intp)
            upper = np.ceil(position).astype(np.intp)
            weight = position - lower
            nearest_depth[depth_cells] = (
                ordered_depth[starts + lower] * (1 - weight)
                + ordered_depth[starts + upper] * weight
            )
            # Keep only observed points around a robust depth reference. This
            # can reject sparse real surfaces as well as near-camera noise;
            # never fill a hole or infer an unobserved surface from the reference.
            raster_rows = np.flatnonzero(
                np.abs(projected[rows, 2] - nearest_depth[keys]) <= depth_band_mm
            )
        else:
            np.minimum.at(nearest_depth, keys, projected[rows, 2])
            raster_rows = np.flatnonzero(
                projected[rows, 2] <= nearest_depth[keys] + depth_band_mm
            )
    if not len(raster_rows):
        return []
    used, inverse = np.unique(keys[raster_rows], return_inverse=True)
    # Median within a cell avoids the positive bias of a nearest-depth raster.
    values = binned_statistic(
        inverse,
        heights[rows[raster_rows]],
        statistic="median",
        bins=np.arange(len(used) + 1) - 0.5,
    ).statistic
    grid = np.zeros(height * width, np.float64)
    known = np.zeros(height * width, bool)
    grid[used] = values
    known[used] = True
    grid, known = grid.reshape(height, width), known.reshape(height, width)
    distance, nearest = distance_transform_edt(~known, return_indices=True)
    fill = ~known & (distance <= fill_distance_cells)
    grid[fill] = grid[tuple(cast(np.ndarray, nearest)[:, fill])]
    filtered = median_filter(grid, size=median_size, mode="constant", cval=0)
    foreground = (filtered >= foreground_min_height_mm).astype(np.uint8)
    if foreground_max_height_mm is not None:
        foreground &= (filtered <= foreground_max_height_mm).astype(np.uint8)
    if plane_color_distance > 0:
        # Learn background appearance only from geometry near the supplied
        # support plane. This is a per-scene model, not an object classifier.
        small = cv2.resize(view.image, (width, height), interpolation=cv2.INTER_AREA)
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        on_plane = known & (np.abs(filtered) <= plane_color_band_mm)
        samples = lab[on_plane]
        if len(samples) >= max(100, color_clusters):
            samples = samples[:: max(1, len(samples) // 10000)].copy()
            cv2.setRNGSeed(0)
            _, assignment, centers = cv2.kmeans(
                samples,
                color_clusters,
                cast(Any, None),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1),
                1,
                cv2.KMEANS_PP_CENTERS,
            )
            if not 0 <= min_background_fraction < 1 / color_clusters:
                raise ValueError(
                    "min_background_fraction must be below 1/color_clusters"
                )
            populations = np.bincount(assignment.ravel(), minlength=color_clusters)
            centers = centers[populations >= min_background_fraction * len(samples)]
            color_distance = np.sqrt(
                np.min(
                    np.sum(
                        (lab[:, :, None, :] - centers[None, None, :, :]) ** 2, axis=3
                    ),
                    axis=2,
                )
            )
            foreground &= (color_distance >= plane_color_distance).astype(np.uint8)
    if close_radius:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * close_radius + 1, 2 * close_radius + 1)
        )
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, cast(Any, 8))
    point_labels = labels[cells[:, 1], cells[:, 0]]
    active = heights[rows] >= foreground_min_height_mm
    if foreground_max_height_mm is not None:
        active &= heights[rows] <= foreground_max_height_mm
    visible = np.zeros(len(rows), bool)
    visible[raster_rows] = True
    point_labels = np.where(active & visible, point_labels, 0)
    counts = np.bincount(point_labels, minlength=count)
    accepted = (stats[:, cv2.CC_STAT_AREA] >= min_component_cells) & (
        counts >= min_points
    )
    accepted[0] = False
    included = accepted[point_labels]
    ordered = rows[included][np.argsort(point_labels[included], kind="stable")]
    starts = np.cumsum(counts[accepted])[:-1]
    return (
        [Segment(group) for group in np.split(ordered, starts)] if len(ordered) else []
    )
