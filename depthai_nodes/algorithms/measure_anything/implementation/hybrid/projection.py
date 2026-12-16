"""Guarded projection for detector operations that consume only integer cells."""
import math

import cv2
import numpy as np


def tilt_matrix(a, b):
    """Two rotations followed by perspective projection onto the tilted plane."""
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    rx = np.array(((1.0, 0.0, 0.0), (0.0, ca, sa), (0.0, -sa, ca)))
    ry = np.array(((cb, 0.0, -sb), (0.0, 1.0, 0.0), (sb, 0.0, cb)))
    r = ry @ rx
    rectify = np.array(
        ((r[2, 2], 0.0, -r[0, 2]), (0.0, r[2, 2], -r[1, 2]), (0.0, 0.0, 1.0))
    )
    return rectify @ r


def eligible(p, view):
    """Check that every consumer's frame and cell boundaries lie on integer pixels."""
    h, w = view.image.shape[:2]
    return (
        p.grabcut_scale in (1, 2, 4, 8)
        and p.visibility_grid_px in (1, 2, 4, 8)
        and float(p.image_margin_px).is_integer()
        and h % p.grabcut_scale == 0
        and w % p.grabcut_scale == 0
    )


def cell_pixels(camera, d, k, matrix):
    """Use binary64 on a bounded domain.

    Send near-boundary rays back to OpenCV.
    """
    inv = 1.0 / camera[:, 2]
    x, y = camera[:, 0] * inv, camera[:, 1] * inv
    r2 = x * x + y * y
    if not r2.max() <= 2:
        return None
    r4 = r2 * r2
    r6 = r4 * r2
    denominator = 1 + d[5] * r2 + d[6] * r4 + d[7] * r6
    if not denominator.min() >= 0.125:
        return None
    radial = (1 + d[0] * r2 + d[1] * r4 + d[4] * r6) / denominator
    if not np.max(np.abs(radial)) <= 2:
        return None
    twice = 2 * x * y
    u = x * radial + d[2] * twice + d[3] * (r2 + 2 * x * x)
    v = y * radial + d[2] * (r2 + 2 * y * y) + d[3] * twice
    depth = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
    if not depth.min() >= 0.5:
        return None
    px = (matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]) / depth
    py = (matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]) / depth
    # A 0.0001 pixel strip covers arithmetic order and FMA variation with
    # considerable margin. No rounding of an ambiguous coordinate is used.
    near = (np.abs(px - np.rint(px)) <= 1e-4) | (np.abs(py - np.rint(py)) <= 1e-4)
    count = int(np.count_nonzero(near))
    if count:
        if count > len(near) // 8:
            return None
        zero = np.zeros(3)
        exact = cv2.projectPoints(camera[near], zero, zero, np.eye(3), d)[0].reshape(
            -1, 2
        )
        # Preserve the entire original block when even the compact OpenCV
        # call lands at a potential floating-point cell tie.
        check = exact * (k[0, 0], k[1, 1]) + k[:2, 2]
        if np.any(np.abs(check - np.rint(check)) <= 1e-8):
            return None
        px[near], py[near] = check.T
    return px, py, count


def cell_tilt(camera, distortion, k):
    """Only for valid camera Z and a canonical affine camera matrix."""
    d = distortion
    if (
        d.shape != (14,)
        or np.any(d[8:12])
        or not np.max(np.abs(d)) <= 64
        or not np.max(np.abs(d[[2, 3, 12, 13]])) <= 0.1
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.max(np.abs(k)) <= 4096
        or camera[:, 2].min() < 0.001
    ):
        return None
    return tilt_matrix(*d[12:])


def radial_interval(d):
    """Bound rational lens magnification for squared radii in [0, 4]."""
    # On each interval the four cubic Bernstein coefficients are the
    # endpoint values and those values plus/minus h/3 times the derivative.
    # For positive denominator coefficients, the quotient is a weighted
    # average of the four coefficient ratios at every point.
    t = np.arange(65) / 16.0

    def cubic(c, b, a):
        values = 1 + t * (c + t * (b + t * a))
        slope = (c + t * (2 * b + 3 * t * a)) / 48.0
        return np.concatenate(
            [values, values[:-1] + slope[:-1], values[1:] - slope[1:]]
        )

    denominator = cubic(*d[5:8])
    if not denominator.min() > 0.126:
        return None
    ratios = cubic(d[0], d[1], d[4]) / denominator
    low, high = ratios.min(), ratios.max()
    if 0.5 < low <= high < 1.5:
        return low - 1e-6, high + 1e-6
    return None


def window_rows(rays, matrix, radial, d, region, scale):
    """Conservative inverse image of a depth window in normalized ray space."""
    sy, sx = region
    # Expand by one pixel before undoing intrinsics and sensor tilt. A
    # homography with positive denominator throughout the rectangle has
    # coordinate extrema at the corners. Never invert lens distortion.
    corners = np.array(
        [
            [u, v, 1.0]
            for u in (sx.start * scale - 1, sx.stop * scale + 1)
            for v in (sy.start * scale - 1, sy.stop * scale + 1)
        ]
    )
    homogeneous = corners @ np.linalg.inv(matrix).T
    if not homogeneous[:, 2].min() > 0.5:
        return None
    uv = homogeneous[:, :2] / homogeneous[:, 2:]
    # |2xy| <= r² and r² + 2x² <= 3r². Bound both tangential terms,
    # then divide by both radial endpoints to include either sign.
    pad = 16 * max(abs(d[2]), abs(d[3])) + 1e-6
    low, high = radial
    a, b = uv.min(axis=0) - pad, uv.max(axis=0) + pad
    x0, y0 = np.minimum(a / low, a / high)
    x1, y1 = np.maximum(b / low, b / high)
    x, y = rays
    return np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
