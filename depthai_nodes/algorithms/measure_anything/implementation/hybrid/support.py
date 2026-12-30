"""Improve segment membership at the base of a tall load."""

import cv2
import numpy as np

from ..callbacks import project_points


def expand(scene, rows, sample_count, axes):
    xyz = scene.cloud.xyz_mm
    stride = len(xyz) // sample_count | 1
    if len(rows) < 120 or np.any(rows % stride):
        return rows
    normal = np.float32(scene.plane.normal)
    offset = scene.plane.offset_mm
    test = xyz[rows[:: max(1, len(rows) // 48)]] @ normal + offset
    if test.max() < 355 or test.min() < 38:
        return rows
    p = xyz[rows]
    z = p @ normal + offset
    levels = np.sort(z)
    high = levels[int(0.995 * len(p))]
    if high < 365 or levels[0] < 39:
        return rows
    c, dims, angle = cv2.minAreaRect(p @ axes.T)
    size = np.float32([max(dims), min(dims)])
    if size[0] < 515 or size[1] < 225 or high < 0.38 * size[0]:
        return rows
    phi = np.deg2rad(angle + 90 * (dims[1] > dims[0]))
    cs, sn = np.cos(phi), np.sin(phi)
    mat = np.float32([[cs, sn], [-sn, cs]])
    # Restrict projection and colour sampling to the lower shelf and
    # a small amount of surrounding support. Include existing upper rows
    # only to test whether the same material covers the whole load.
    cloud = xyz[::stride]
    h = cloud @ normal + offset
    band = (h > 0.04 * high) & (h < 0.31 * high)
    sample = rows[:: max(1, len(rows) // 190)] // stride
    band[sample[h[sample] > 0.60 * high]] = True
    idx = np.flatnonzero(band)
    xy = cloud[idx] @ (mat @ axes).T - mat @ np.float32(c)
    near = np.max(abs(xy) / (size * 0.5 + min(290, 0.265 * size[0])), axis=1) < 1.0
    idx = idx[near]
    xy = xy[near]
    if len(idx) < 28:
        return rows
    view = next(v for v in scene.views if v.role == "color")
    uv = project_points(cloud[idx], view)
    if not np.isfinite(uv).all() or len(idx) > 32000:
        return rows
    color = cv2.remap(
        view.image,
        np.float32(uv[:, :2]).reshape(-1, 1, 2),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0].astype(np.float32)
    color /= np.maximum(35.0, color.sum(1, keepdims=True))
    inner = np.max(abs(xy) / size, axis=1) < 0.515
    lower = (h[idx] < 0.31 * high) & (h[idx] > 0.011 * uv[:, 2])
    strong = np.sum((color - 1 / 3) ** 2, axis=1) > 0.058**2
    # Estimate the shelf color close to contact. Points higher on the
    # lower wall may belong to a different object resting on this shelf.
    core = inner & lower & strong
    bottom = core & (h[idx] < 0.16 * high)
    if np.count_nonzero(bottom) >= 18:
        core = bottom
    if core.sum() < max(18, 0.17 * np.sum(lower & inner)):
        return rows
    tone = np.median(color[core], axis=0)
    match = np.sum((color - tone) ** 2, axis=1) < 0.066**2
    if match[~lower].sum() > 0.65 * (~lower).sum():
        return rows
    mask = match & lower & strong
    if mask.sum() < max(20, 0.4 * core.sum()):
        return rows
    area = xy[mask]
    pitch = max(16.0, size[0] * 0.026)
    a, b = np.clip(np.int32(area / pitch + 48), 0, 95).T
    code = a + 96 * b
    zmap = np.bincount(code, minlength=96 * 96).reshape(96, 96).astype(np.float32)
    support = cv2.boxFilter(zmap, -1, (3, 3), normalize=False).ravel()[code]
    valid = support >= max(2, 0.0014 * len(area))
    if valid.sum() < 20:
        return rows
    lo, hi = np.quantile(area[valid], [0.007, 0.993], axis=0)
    span = (hi - lo) / size
    shift = abs(hi + lo) / 2 / size
    if min(span) < 0.45 or span[0] > 1.35 or span[1] > 2.0:
        return rows
    if max(shift) > 0.175 or shift[0] > 0.145:
        return rows
    inside = ((xy > lo - pitch * 0.5) & (xy < hi + pitch * 0.5)).all(axis=1)
    take = mask & inside
    orig = rows // stride
    keep = np.zeros(len(h), bool)
    keep[orig] = h[orig] > 0.31 * high
    keep[idx[take]] = True
    keep[
        idx[inside & np.isin(idx, orig, assume_unique=True) & (h[idx] > 0.217 * high)]
    ] = True
    final = np.flatnonzero(keep)
    common = keep[orig].sum()
    if len(final) < 0.63 * len(rows) or len(rows) + len(
        final
    ) - 2 * common < 0.025 * len(rows):
        return rows
    return final.astype(np.int32) * stride
