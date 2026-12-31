"""Constrained circular-rim fit with a separately supported extension."""

import numpy as np

from ..callbacks import Cuboid


def handled(base, axes, xy, z, location, sides, high):
    """Align the long axis with the extension of a hollow vessel.

    A minimum-area box often sits diagonally across a handle. Accept
    the inferred axis only if elevations across a wide arc support a
    common radius, with the remaining outer points on the same side.
    """
    if (
        len(z) < 70
        or sides[1] < 22
        or sides[1] < 0.37 * sides[0]
        or not 0.32 * sides[1] < high < 3 * sides[1]
    ):
        return None
    top = z >= 0.91 * high
    q = xy[top]
    if len(q) < 16:
        return None
    points = q[:: 1 + len(q) // 1000].astype(float) - location
    rhs = (points * points).sum(1)
    mat = np.column_stack([2 * points, np.ones(len(points))])
    cov = mat.T
    for _ in range(5):
        try:
            fit = np.linalg.solve(cov @ mat, cov @ rhs)
        except np.linalg.LinAlgError:
            return None
        radius_sq = fit[2] + fit[0] * fit[0] + fit[1] * fit[1]
        if radius_sq < 1:
            return None
        r = np.sqrt(radius_sq)
        # Scale the algebraic distance by the derivative of r².
        err = (mat @ fit - rhs) / (2 * r * max(1.0, 0.07 * r))
        cov = mat.T / (1 + err * err)
    if not 0.32 * sides[1] < r < 0.71 * sides[1]:
        return None
    center = location + fit[:2]
    uv = (xy - center) / r
    rad = np.sqrt(np.einsum("ij,ij->i", uv, uv))
    rim = top & (abs(rad - 1.0) < 0.145)
    if rim.sum() < 0.73 * top.sum():
        return None
    bins = np.int32((np.arctan2(uv[rim, 1], uv[rim, 0]) + np.pi) * (12 / np.pi))
    if np.count_nonzero(np.bincount(bins)) < 10:
        return None
    raised = z > 0.35 * high
    ext = (rad > 1.31) & raised
    vec = uv[ext]
    if not max(4, 0.013 * len(z)) < len(vec) < 0.23 * len(z):
        return None
    direction = vec.sum(0)
    if np.linalg.norm(direction) < 0.92 * rad[ext].sum():
        return None
    sx, sy = (vec * vec).sum(0)
    cross = vec[:, 0] @ vec[:, 1]
    if np.hypot(sx - sy, 2 * cross) < 0.87 * (sx + sy):
        return None
    angle = 0.5 * np.arctan2(2 * cross, sx - sy)
    axis = np.array([np.cos(angle), np.sin(angle)])
    if axis @ direction < 0:
        axis = -axis
    along = uv @ axis
    outer = np.sort(along[raised])
    tip = outer[-int(0.005 * len(outer)) - 1]
    if not 1.43 < tip < 2.8:
        return None
    wall = np.sort(rad[(abs(along) < 1.07) & (z > 0.13 * high)])
    if len(wall) < 10:
        return None
    radius = min(1.19, max(1.0, wall[-1 - int(0.01 * len(wall))]) + 0.02)
    back = 0.45 + 0.55 * radius
    center += 0.5 * r * (tip - back) * axis
    d = np.sort(z[(abs(rad - 1) < 0.22) & top])
    height = 0.22 * d[len(d) // 2] + 0.78 * d[int(0.9 * len(d))]
    return Cuboid(
        tuple(base + center @ axes),
        tuple(axis @ axes),
        r * (tip + back),
        2 * r * radius,
        height,
    )


def shoulder_section(unit, z, size, center, high, spacing, fill):
    """Bound a round body when the base is absent from the sample."""
    if len(z) < 65 or size[1] < 0.59 * size[0] or not 0.64 < fill < 0.94:
        return None
    if high > 2.3 * size[0]:
        # A small cap above a wide shoulder constrains the axis even if
        # only one side of the body is visible.
        upper = z > 0.925 * high
        lower = z < 0.76 * high
        if upper.sum() < 0.21 * len(z) or lower.sum() < max(16, 0.05 * len(z)):
            return None
        cap = unit[:, upper]
        reach = np.ptp(cap, axis=1)
        if max(reach) > 0.81 or min(reach) < 0.15:
            return None
        offset = cap.mean(1)
        radial = (unit[:, lower] - offset[:, None]) * size[:, None]
        distances = np.sort(np.sqrt(np.sum(radial**2, axis=0)))
        radius = distances[int(0.97 * len(distances))]
        if not 0.48 * size[0] < radius < 0.79 * size[0] or np.sum(
            distances > 0.72 * radius
        ) < 0.45 * len(distances):
            return None
        diameter = 2 * (radius + min(1.35 * spacing, 0.08 * radius))
        return center + offset * size, diameter, 0.0
    if not 0.8 * size[0] < high < 1.38 * size[0] or size[1] < 0.73 * size[0]:
        return None
    # When all observed points are above the equator, fit a sphere to
    # the curved upper surface. Reject a plane and weakly curved caps.
    if z.min() < 0.5 * high or np.count_nonzero(z > 0.8 * high) > 0.84 * len(z):
        return None
    points = np.column_stack(((unit * (size[:, None] / high)).T, z / high))
    v = np.sum(points**2, 1)
    mat = np.column_stack((2 * points, np.ones(len(v))))
    fit, _, rank, _ = np.linalg.lstsq(mat, v, rcond=None)
    if rank != 4 or fit[2] * high >= z.min():
        return None
    r2 = fit[:3] @ fit[:3] + fit[3]
    if r2 <= 0:
        return None
    r = np.sqrt(r2)
    top = r + fit[2]
    if not 0.94 < top < 1.06 or np.std(mat @ fit - v) > 0.44 * np.std(v):
        return None
    radius = r * high
    if not 0.51 * size[0] < radius < 0.70 * size[0] or max(abs(fit[:2])) > 0.22:
        return None
    diameter = 2 * radius + min(1.5 * spacing, 0.13 * radius)
    height = 0.65 * top * high + 0.35 * diameter
    return center + fit[:2] * high, diameter, height
