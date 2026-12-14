"""Optional photometric evidence for original observed scene rows.

Patch correlation is a heuristic consistency check, not a reconstruction or a visibility
certificate. Missing, out-of-frame and low-texture evidence keeps the original points.
The caller must establish target eligibility independently; point filtering is not a
visibility certificate.
"""

from typing import cast

import cv2
import numpy as np

from ..callbacks import project_points


def _local_patch_warp(points, left, right):
    """Local calibrated affine map for a left-camera tangent sampling plane.

    This corrects camera roll, pixel scale and local distortion, not unknown object-
    surface slant. Sampling probes never become measured geometry.
    """
    axes = np.asarray(left.scene_to_camera_mm)[:2, :3]
    derivatives = []
    for view in (left, right):
        columns = []
        for axis in axes:
            plus = project_points(points + axis, view)[:, :2]
            minus = project_points(points - axis, view)[:, :2]
            columns.append((plus - minus) / 2)
        derivatives.append(np.stack(columns, axis=2))
    a, b = derivatives
    determinant = a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]
    valid = (
        np.isfinite(a).all(axis=(1, 2))
        & np.isfinite(b).all(axis=(1, 2))
        & (np.abs(determinant) > 1e-12)
    )
    # Edge-on or numerically collapsed sampling planes cannot support a fair
    # patch comparison. Treat either camera's degeneracy as unknown evidence.
    indices = np.flatnonzero(valid)
    for derivative in (a, b):
        singular = np.linalg.svd(derivative[indices], compute_uv=False)
        valid[indices] &= (singular[:, 0] > 0) & (
            singular[:, 1] > 1e-4 * singular[:, 0]
        )
    warp = np.full(a.shape, np.nan)
    inverse = np.stack(
        (a[valid, 1, 1], -a[valid, 0, 1], -a[valid, 1, 0], a[valid, 0, 0]), axis=1
    ).reshape(-1, 2, 2)
    inverse /= determinant[valid, None, None]
    candidate = b[valid] @ inverse
    singular = np.linalg.svd(candidate, compute_uv=False)
    stable = (singular[:, 0] > 0) & (singular[:, 1] > 1e-4 * singular[:, 0])
    warp[np.flatnonzero(valid)[stable]] = candidate[stable]
    return warp


def stereo_consistent_rows(
    scene,
    rows,
    *,
    minimum_ncc=0.6,
    patch_radius_px=2,
    min_patch_std=5.0,
):
    if not np.isfinite(minimum_ncc) or not -1 <= minimum_ncc <= 1:
        raise ValueError("minimum_ncc must be finite and in [-1,1]")
    if type(patch_radius_px) not in (int,) or not 1 <= patch_radius_px <= 8:
        raise ValueError("patch_radius_px must be an integer from 1 to 8")
    if not np.isfinite(min_patch_std) or min_patch_std <= 0:
        raise ValueError("min_patch_std must be positive and finite")
    left = next((v for v in scene.views if v.role == "left"), None)
    right = next((v for v in scene.views if v.role == "right"), None)
    if left is None or right is None or not len(rows):
        return rows
    points = scene.cloud.xyz_mm[rows]
    views = (left, right)
    projected = [project_points(points, view) for view in views]
    valid = np.ones(len(rows), dtype=bool)
    images = []
    radius = patch_radius_px
    for coordinates, view in zip(projected, views):
        height, width = view.image.shape[:2]
        valid &= (
            np.isfinite(coordinates).all(axis=1)
            & (coordinates[:, 2] > 0)
            & (coordinates[:, 0] >= radius)
            & (coordinates[:, 0] < width - radius - 1)
            & (coordinates[:, 1] >= radius)
            & (coordinates[:, 1] < height - radius - 1)
        )
        images.append(
            view.image
            if view.image.ndim == 2
            else cv2.cvtColor(view.image, cv2.COLOR_RGB2GRAY)
        )
    positions = np.flatnonzero(valid)
    dx, dy = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1))
    dx, dy = dx.ravel(), dy.ravel()
    keep = np.ones(len(rows), dtype=bool)
    # OpenCV remap has a signed-short matrix-size limit. Each matrix here has
    # <=10000 rows and <=289 patch samples, independent of cloud size.
    for start in range(0, len(positions), 10000):
        batch = positions[start : start + 10000]
        warp = _local_patch_warp(points[batch], left, right)
        offsets = warp @ np.stack((dx, dy))
        right_x = projected[1][batch, 0, None] + offsets[:, 0]
        right_y = projected[1][batch, 1, None] + offsets[:, 1]
        height, width = right.image.shape[:2]
        usable = (
            np.isfinite(offsets).all(axis=(1, 2))
            & (right_x >= 0).all(axis=1)
            & (right_x < width - 1).all(axis=1)
            & (right_y >= 0).all(axis=1)
            & (right_y < height - 1).all(axis=1)
        )
        right_x, right_y = right_x[usable], right_y[usable]
        batch = batch[usable]
        if not len(batch):
            continue
        patches, deviations = [], []
        for view_index, (coordinates, image) in enumerate(zip(projected, images)):
            x = np.float32(
                coordinates[batch, 0, None] + dx if view_index == 0 else right_x
            )
            y = np.float32(
                coordinates[batch, 1, None] + dy if view_index == 0 else right_y
            )
            patch = cv2.remap(
                image, cast(np.ndarray, x), cast(np.ndarray, y), cv2.INTER_LINEAR
            ).astype(np.float32)
            patch -= patch.mean(axis=1, keepdims=True)
            patches.append(patch)
            deviations.append(np.sqrt(np.mean(patch**2, axis=1)))
        known = (deviations[0] >= min_patch_std) & (deviations[1] >= min_patch_std)
        correlation = np.sum(patches[0][known] * patches[1][known], axis=1) / (
            len(dx) * deviations[0][known] * deviations[1][known]
        )
        keep[batch[known]] = correlation >= minimum_ncc
    return rows[keep]
