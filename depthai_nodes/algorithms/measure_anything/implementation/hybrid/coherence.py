"""Cross-scale agreement between competing regions."""

import cv2
import numpy as np


def _surface(uv, h):
    """Summarize depth coverage on each side and at the upper corners."""
    n = len(h)
    (u, v), dims, angle = cv2.minAreaRect(uv)
    theta = np.deg2rad(angle + 90 * (dims[1] > dims[0]))
    c, s = np.cos(theta), np.sin(theta)
    extent = np.maximum(1, np.float32([max(dims), min(dims)]))
    rot = np.float32([[c, s], [-s, c]]) / extent[:, None]
    p = (uv - np.float32([u, v])) @ rot.T
    radius = np.abs(p)
    fringe = radius.max(1)
    f = np.minimum(radius[:, 0], radius[:, 1])
    q = np.sort(h)[
        np.int32(np.array([0.02, 0.18, 0.35, 0.55, 0.72, 0.90, 0.96, 0.995]) * n)
    ]
    dz = h / q[-1]
    upper = dz > 0.72
    lower = dz < 0.44
    footprint = np.ptp(p[upper], axis=0)
    mean = p.mean(0)
    corner = np.mean(f > 0.32)
    width = np.mean(radius > 0.42, 0)
    centroid = np.abs(np.mean(p[upper], 0) - mean)
    x, y = np.int32(np.clip((p + 0.50) * 8, 0, 7)).T
    bins = x * 8 + y
    occ = np.bincount(bins, minlength=64)
    peak = np.zeros(64, np.float32)
    np.maximum.at(peak, bins, dz)
    mask = occ > 0
    znear = np.mean(peak >= 0.85)
    compact = np.mean(np.maximum(peak - 0.78, 0))
    low = np.mean((peak < 0.5) & mask)
    count = np.sum(occ > n * 0.006)
    core = dz[fringe < 0.32]
    center = core.mean() if len(core) > 0 else 0
    along = np.abs((p.T @ (dz - dz.mean())) / n)
    return np.array(
        [
            *np.log(extent),
            *np.abs(mean),
            *np.mean(radius, 0),
            *width,
            *along,
            corner,
            *footprint,
            *centroid,
            center,
            len(core) / n,
            *np.mean(radius[upper], 0),
            np.mean(fringe[upper] > 0.41),
            np.mean(lower),
            np.mean(upper),
            np.mean(mask),
            znear,
            compact,
            low,
            count / 64,
            np.mean(fringe > 0.48),
            np.mean(fringe > 0.40),
            np.std(peak[mask]),
            *(q[[0, 1, 2, 4, 6]] / q[-1]),
            np.log(n / np.prod(extent)),
            np.mean((f > 0.3) & upper),
        ]
    )


def compare(groups, frames=None):
    """Compare footprint statistics within each set of overlapping proposals."""
    n = len(groups)
    base = np.array([f[:42] for _, r, f in groups])
    levels = np.array([lv for lv, _r, _f in groups])
    extra = np.zeros((n, 7))
    for j, (level, _r, f) in enumerate(groups):
        if level == 6:
            extra[j] = f[-7:]
    # Use original point ownership to compare the support of competing
    # proposals without making assumptions about their in-plane rotation.
    # Compress row indices to the union of the proposals. Only unresolved
    # scenes with a bounded number of hypotheses enter this step.
    rows = np.unique(np.concatenate([r for _, r, _ in groups]))
    bitmap = np.zeros((n, len(rows)), np.float32)
    for k, (_level, r, _f) in enumerate(groups):
        bitmap[k, np.searchsorted(rows, r)] = 1
    common = bitmap @ bitmap.T
    counts = np.diag(common)
    proportion = common / counts[:, None]
    other = proportion.T
    smaller = np.maximum(proportion, other)
    larger = np.minimum(proportion, other)
    hit = smaller > 0.32
    inner = hit & (proportion < 0.43) & (other > 0.58)
    outer = hit & (other < 0.43) & (proportion > 0.58)
    coverage = hit.sum(1)
    strengths = np.column_stack(
        [
            coverage,
            (larger > 0.6).sum(1),
            (larger > 0.85).sum(1),
            inner.sum(1),
            outer.sum(1),
            (hit & (levels[None, :] == 0)).sum(1),
            (hit & (levels[None, :] == 6)).sum(1),
            np.sum(proportion * hit, 1) / coverage,
            np.sum(other * hit, 1) / coverage,
            np.sum(common * hit, 1) / np.maximum(1, common.sum(1)),
        ]
    )
    values = base[:, [0, 1, 3, 4, 5, 6, 7, 18, 19, 23, 26, 27, 30, 39]]
    centr = values - hit @ values / coverage[:, None]
    v = np.where(hit[:, :, None], values[None, :, :], np.inf)
    lo = v.min(1)
    hi = np.where(hit[:, :, None], values[None, :, :], -np.inf).max(1)
    extrema = np.column_stack(
        [(hi - values)[:, [0, 3, 4, 5, 6, 10]], (values - lo)[:, [0, 3, 4, 5, 6, 10]]]
    )
    features = np.column_stack(
        (
            base,
            levels == 0,
            levels == 1,
            levels == 2,
            levels == 3,
            levels == 4,
            levels == 5,
            levels == 6,
            extra,
            strengths,
            centr,
            extrema,
        )
    )
    if frames is None:
        return features
    # In unresolved scenes, distinguish connected faces of one load
    # from a single piece with stronger texture or more depth samples.
    surface = np.array([_surface(xy, heights) for xy, heights in frames])
    appearance = np.array([f[42:55] for _, _, f in groups])
    values = np.column_stack(
        (
            surface[:, [0, 1, 6, 7, 10, 11, 12, 15, 19, 21, 23, 26, 27, 30, 34, 35]],
            appearance[:, [5, 7, 10]],
        )
    )
    relative = values - (hit @ values) / coverage[:, None]
    return np.column_stack((features, appearance, surface, relative))
