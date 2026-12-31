"""Oriented footprint and elevation from parcel points in their own local frame."""

import cv2
import numpy as np

from ..callbacks import Cuboid, PointCloud, SupportPlane
from .calibration import correct, describe
from .continuity import EDGE_EPS, cell_indices, dense_band, surface_features
from .rim import handled, shoulder_section


def _local(xyz, plane):
    normal = np.asarray(plane.normal, dtype=float)
    anchor = xyz[0].astype(float)
    base = anchor - (anchor @ normal + plane.offset_mm) * normal
    delta = xyz[:: max(1, len(xyz) // 48)] - base
    delta -= (delta @ normal)[:, None] * normal
    norm = np.einsum("ij,ij->i", delta, delta)
    i = norm.argmax()
    if norm[i] < 1e-8:
        return None
    along = delta[i] / np.sqrt(norm[i])
    axes = np.array([along, np.cross(normal, along), normal])
    coords = np.float32((xyz - base) @ axes.T)
    return base, axes[:2], np.ascontiguousarray(coords[:, :2]), coords[:, 2].copy()


def _rotation(hull):
    _, (a, b), angle = cv2.minAreaRect(hull)
    if 4 <= len(hull) <= 128 and min(a, b) > 0.90 * max(a, b):
        # On round bodies several hull edges can give indistinguishable
        # bounding areas. Break such ties with the parcel's own local
        # axis. Limit the quadratic projection to small, compact hulls.
        xy = hull.reshape(-1, 2).astype(float)
        edge = np.roll(xy, -1, axis=0) - xy
        edge /= np.linalg.norm(edge, axis=1, keepdims=True)
        along = np.ptp(xy @ edge.T, axis=0)
        across = np.ptp(xy @ np.stack((-edge[:, 1], edge[:, 0])), axis=0)
        area = along * across
        tied = np.flatnonzero(area <= area.min() * (1 + 2 * EDGE_EPS))
        if len(tied) > 1:
            i = tied[np.argmax(np.abs(edge[tied, 0]))]
            c, s = edge[i]
            if across[i] > along[i] * (1 + 2 * EDGE_EPS):
                c, s = -s, c
            return np.array([[c, s], [-s, c]])
    t = np.deg2rad(angle + 90 * (b > a))
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, s], [-s, c]])


def _clamp(t):
    return min(1.0, max(0.0, t))


def _roof(unit, z, levels, size, span, shoulder, rim, mode):
    """Combine the level interior and the supported crest of non-flat roofs."""
    resolution = min(16, max(4, int(np.sqrt(len(z) / 9))))
    a, b = cell_indices(unit, size, resolution)
    cell = a * resolution + b
    nc = resolution * resolution
    pop = np.bincount(cell, minlength=nc)
    crest = np.zeros(nc, np.float32)
    np.maximum.at(crest, cell, z)
    top = z >= crest[cell] - max(4, 0.05 * levels[-1])
    count = np.bincount(cell[top], minlength=nc)
    avg = np.bincount(cell[top], z[top], minlength=nc) / np.maximum(count, 1)
    valid = pop >= max(2, 0.12 * len(z) / nc)
    if np.sum(valid) < 6:
        return float(levels[-1])
    verts = np.sort(avg[valid])
    mid, upper, high, peak = verts[
        np.int32(np.array([0.54, 0.85, 0.95, 0.988]) * (len(verts) - 1) + 0.5)
    ]
    weight = _clamp(((high - mid) / max(high, 20.0) - 0.06) / 0.06)
    spire = _clamp(((peak - upper) / max(high, 20.0) - 0.05) / 0.05)
    cell_top = mid + weight * (high - mid + spire * (peak - high))
    p50, p70, p80, p90, p95, p98, p995, p999 = levels[
        np.int32(
            np.array([0.5, 0.7, 0.8, 0.90, 0.95, 0.98, 0.995, 0.999]) * (len(z) - 1)
            + 0.5
        )
    ]
    band = max(1.0, p995 * 0.02)
    edge = np.maximum(abs(unit[0]), abs(unit[1]))
    inner = np.sort(z[edge < 0.3 - EDGE_EPS])
    center = inner[int(0.55 * len(inner))] if len(inner) > 0.05 * len(z) else mode
    # The upper mode can come from the rim of a hollow vessel. An interior
    # below the global median then describes its bottom, not its height.
    level = 0.5 * mode + 0.25 * (max(p50, center) + p70)
    tip = min(p999, p995 + 1.5 * (p995 - p98))
    crest_edges = edge[z >= 0.96 * p995]
    compact = np.count_nonzero(crest_edges < 0.33) / len(crest_edges)
    cap = 0.5 * (span[0] + span[1])
    flank = 0.5 * (shoulder[0] + shoulder[1])
    ratio = p995 / size[0]
    if ratio < 0.29 and size[0] > 600:
        height = 0.5 * p90 + 0.5 * (2 * p70 - p50)
        if size[1] < 0.28 * size[0] and cap < 0.66:
            return max(height, high)
        return height
    if (
        size[0] > 650
        and 0.29 < ratio < 0.55
        and compact > 0.50
        and cap < 0.80
        and flank > 0.89
    ):
        # A rounded central hump on a broad base has weak lateral sampling.
        return tip + min(0.26 * p995, 1.65 * (p995 - p90))
    if p995 > 470 and size[0] > 650 and cap < 0.84 and p50 < 0.76 * p95:
        # The upper support falls away over an exposed ledge. A taper
        # through successive upper intervals distinguishes a soft crest
        # from a dense plateau, where an extreme sample is usually noise.
        slope = _clamp(((p95 - p80) / max(1.0, p995) - 0.13) / 0.24)
        plateau = _clamp(((p95 - p80) / max(1.0, p995 - p95) - 2.5) / 4.0)
        height = p95 + (0.25 + 0.5 * plateau) * (p98 - p95) + 0.5 * slope * (p995 - p98)
        # On a narrow, sloping top, point density is highest on the
        # lower ledge. Let the occupied cell crests set the upper bound.
        slope = _clamp((0.88 - p80 / p995) / 0.10)
        narrow = _clamp((0.69 - cap) / 0.17)
        return height + slope * narrow * max(0, high - height)
    if p995 > 520 and size[0] > 650:
        # The thinner the crest, the more a few high returns matter.
        plateau = max(mode, min(mid, p90))
        if p50 < 0.85 * p95:
            if p999 - p995 > 1.8 * (p995 - p95):
                return 0.5 * (p90 + p95)
            return 0.5 * (upper + p95) + _clamp(((p95 - p80) / band - 3) / 9) * (
                p995 - p95
            )
        support = _clamp(((p95 - p50) / band - 2.7) / 2.0)
        return 0.5 * (p90 + plateau) + support * (p95 - 0.5 * (p90 + plateau))
    if ratio > 2.1 or (ratio > 1.12 and cap < 0.8):
        if (
            ratio > 2.20
            and p50 < 0.90 * p995
            and p90 < 0.97 * p995
            and levels[0] > 0.43 * p995
        ):
            return tip + min(0.16 * p995, 0.70 * (p995 - p50))
        if ratio > 2.45 and cap < 0.84 and p50 < 0.89 * p995 and p90 < 0.95 * p995:
            # Extrapolate the decreasing cross section of a stem above
            # the last supported layer by one crest interval.
            return tip + min(0.05 * p995, 0.5 * (p995 - p95))
        if p50 > 0.945 * p995:
            return level
        if 0.25 < cap < 0.76 and flank < 0.94 and p995 > 300:
            return tip + min(0.12 * p995, p995 - p95)
        return tip
    if ratio > 1.05 and cap >= 0.82 and p50 < 0.86 * p995 and p95 > 0.91 * p995:
        outside = 0.5 * (p90 + p95) if p50 < 0.73 * p995 else 0.5 * (p80 + mode)
        return 0.35 * cell_top + 0.30 * (p98 + p995) * 0.5 + 0.35 * outside
    if cap < 0.82:
        if flank < 0.93 and ratio > 0.9 and p50 < 0.8 * p995:
            return tip + min(0.095 * p995, p995 - p95)
        if compact < 0.22 and p50 > 0.60 * p995 and p995 < 200:
            return max(mode, p70)
        return 0.4 * p98 + 0.6 * p995
    if p50 < 0.73 * p995:
        return 0.5 * p90 + 0.5 * p95
    if rim > 0.32 and compact < 0.18 and p995 - p95 > band:
        return 0.35 * p98 + 0.65 * upper
    mix = _clamp((p95 - p50) / (band * 6) - 0.55)
    return level + mix * (0.5 * (p80 + mode) - level)


def _rim_height(unit, z, levels, size, fill, pitch):
    """Minimum height supported by the raised lip of a hollow vessel."""
    n = len(z)
    if n < 36 or not 0.70 < fill < 0.90 or min(size) < 0.84 * max(size):
        return 0.0
    peak = levels[int(0.995 * (n - 1) + 0.5)]
    if peak < max(size) or levels[n // 5] > 0.8 * peak:
        return 0.0
    band = levels[int(0.95 * (n - 1) + 0.5)]
    upper = unit[:, z >= band - 0.001]
    if np.mean(np.max(np.abs(upper), axis=0) > 0.40 + EDGE_EPS) < 0.60:
        return 0.0
    # Limit the contribution of an isolated high sample above the rim.
    shoulder = levels[int(0.98 * (n - 1) + 0.5)]
    return min(peak, shoulder + max(2.0 * pitch, shoulder - band))


def _circle(uv, z, center, size, high):
    # A vertical cylinder seen from one side has an arc of measured wall
    # returns. Fit the circle in local coordinates and verify radial residuals.
    keep = (z > 0.16 * high) & (z < 0.79 * high)
    if keep.sum() < max(20, 0.09 * len(z)):
        return None
    xy = ((uv[:, keep].T - center) / size[0]).astype(float)
    design = np.column_stack((2 * xy, np.ones(len(xy))))
    y = np.sum(xy**2, 1)
    try:
        fit = np.linalg.solve(design.T @ design, design.T @ y)
    except np.linalg.LinAlgError:
        return None
    rad = np.sqrt(np.maximum(0, fit[2] + fit[:2] @ fit[:2]))
    if not 0.36 < rad < 0.60:
        return None
    error = np.sqrt(np.mean((design @ fit - y) ** 2)) / (2 * rad**2)
    if error > 0.075 or np.linalg.norm(fit[:2]) > 0.40:
        return None
    diam = max(size[0], 2 * rad * size[0])
    return center + fit[:2] * size[0], np.full(2, diam)


def _shoulder(unit, z, center, size, high):
    """Estimate a missing round rim from a sloping section of its wall."""
    if len(z) < 120 or high < size[0] * 1.45 or size[1] > 0.84 * size[0]:
        return None
    depth = 1 - z.astype(float) / high
    if np.mean(depth > 0.3) > 0.04 or np.std(depth) < 0.012:
        return None
    x, y = unit * (size[:, None] / size[0])
    # On a surface of revolution r² varies almost linearly with depth
    # immediately below a rounded cap. Solve for its centre and slope.
    matrix = np.column_stack((2 * x, 2 * y, depth, np.ones(len(depth))))
    sq = x * x + y * y
    coef, _, rank, _ = np.linalg.lstsq(matrix, sq, rcond=None)
    offset = coef[:2]
    if rank != 4 or coef[2] <= 0 or np.linalg.norm(offset) > 0.7:
        return None
    r2 = (x - offset[0]) ** 2 + (y - offset[1]) ** 2
    if np.std(matrix @ coef - sq) > 0.32 * np.std(r2):
        return None
    k = int(0.985 * len(r2))
    diameter = 2 * np.sqrt(np.partition(r2, k)[k])
    if not 1.03 < diameter < 1.72:
        return None
    return center + offset * size[0], np.full(2, diameter * size[0])


def _wall_support(xy, z, height, length):
    """Reject a sparse fringe under a stable vertical body."""
    if height < 1.35 * length or len(z) < 35:
        return None
    upper = z >= 0.65 * height
    if upper.sum() < max(24, 0.28 * len(z)):
        return None
    center, sides, angle = cv2.minAreaRect(xy[upper])
    if min(sides) < max(1, 0.65 * max(sides)) or max(sides) < 0.54 * length:
        return None
    angle = np.deg2rad(angle)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.float32([[c, s], [-s, c]]) / np.float32(sides)[:, None]
    uv = (xy - np.float32(center)) @ rot.T
    radius = np.abs(uv).max(1)
    if radius.max() < 0.58:
        return None
    outer = radius > 0.52
    # The number of edge samples grows with perimeter. A filled base
    # spanning a substantial fraction of the cloud should stay intact.
    n = len(z)
    if np.count_nonzero(outer) > min(0.35 * n, max(0.08 * n, 3 * np.sqrt(n))):
        return None
    if min(np.ptp(uv[z > 0.82 * height], axis=0)) < 0.74:
        return None
    if max(np.ptp(uv[z > 0.42 * height], axis=0)) > 1.5:
        return None
    return (z > 0.40 * height) | ~outer


def _sparse_crest(base, axes, xy, z, levels, high, size):
    """Fit the compact upper strip of a small object with a diffuse skirt.

    Restrict this to clouds with little evidence near the support plane.
    A large load with several tiers can have the same crest, but the
    lower layers are part of its footprint.
    """
    if (
        size[0] > 420
        or size[1] < 0.62 * size[0]
        or levels[len(z) // 50] < 0.20 * high
        or levels[len(z) // 2] > 0.75 * high
    ):
        return None
    top = xy[z > 0.80 * high]
    if not max(12, 0.08 * len(z)) <= len(top) <= 0.45 * len(z):
        return None
    center, sides, angle = cv2.minAreaRect(top)
    length, width = max(sides), min(sides)
    if not (
        0.85 * length < high < 2.5 * length
        and 0.15 * length < width < 0.50 * length
        and 0.50 * size[0] < length < 0.85 * size[0]
    ):
        return None
    pitch = np.sqrt(length * width / len(top))
    if not 3 < pitch < 22:
        return None
    middle = xy[(z > 0.32 * high) & (z < 0.73 * high)]
    if len(middle) < 10:
        return None
    theta = np.deg2rad(angle + 90 * (sides[1] > sides[0]))
    c, s = np.cos(theta), np.sin(theta)
    basis = np.array([[c, s], [-s, c]])
    shift = np.median((middle - center) @ basis.T, axis=0)
    # A shift across the short axis can indicate a missing flank. Only
    # correct for it when at least four pitches span the visible width.
    shift[1] *= _clamp(width / pitch - 3)
    limit = np.array([0.17 * length, 0.45 * width])
    shift = np.clip(shift, -limit, limit)
    origin = base + (center + shift @ basis) @ axes
    return Cuboid(
        tuple(origin),
        tuple(basis[0] @ axes),
        length + 0.6 * pitch,
        width + 0.7 * pitch + 2 * abs(shift[1]),
        high + pitch,
    )


def measure(
    parcel: PointCloud, plane: SupportPlane, *, calibration=None
) -> Cuboid | None:
    xyz = parcel.xyz_mm
    if len(xyz) < 4:
        return None
    local = _local(xyz, plane)
    if local is None:
        return None
    base, axes, xy, z = local
    levels = np.sort(z)
    high = levels[int(0.995 * (len(z) - 1))]
    if high <= 0:
        return None
    keep = z >= 0.055 * high
    if high > 500 and len(z) > 400:
        # A low skirt far outside a well-supported rectangular roof can
        # determine the orientation of the whole parcel. Keep the roof.
        upper = z > 0.65 * high
        roof = cv2.convexHull(xy[upper])
        _, dims, _ = cv2.minAreaRect(roof)
        if cv2.contourArea(roof) > 0.75 * dims[0] * dims[
            1
        ] and upper.sum() > 0.34 * len(z):
            reach = np.ptp(xy[keep].T, axis=1)
            edge = np.ptp(xy[upper].T, axis=1)
            if (
                np.any(reach > edge * 1.38)
                and np.min(dims) > 0.80 * max(dims)
                and upper.sum() > 0.53 * len(z)
            ):
                keep = z > 0.54 * high
    if keep.sum() < max(10, len(z) * 0.25):
        keep = z > 0
    hull = cv2.convexHull(xy[keep])
    support = _wall_support(xy, z, high, max(cv2.minAreaRect(hull)[1]))
    if support is not None and not np.all(support):
        xy, z = xy[support], z[support]
        keep = keep[support]
        levels = np.sort(z)
        high = levels[int(0.995 * (len(z) - 1))]
        hull = cv2.convexHull(xy[keep])
    rot = _rotation(hull)
    uv = (xy @ rot.T.astype(np.float32)).T.copy()
    order = np.sort(uv[:, keep], axis=1)
    cut = int(order.shape[1] * 0.001)
    low, upper = order[:, cut], order[:, -1 - cut]
    center = (low + upper) / 2
    size = np.maximum(1.0, upper - low)
    unit = (uv - center[:, None]) / size[:, None]
    fill = cv2.contourArea(hull) / (size[0] * size[1])
    spacing = np.sqrt(size[0] * size[1] / len(z))
    top = z > 0.85 * high
    span = np.ptp(unit[:, top], axis=1)
    shoulder = np.ptp(unit[:, z > 0.55 * high], axis=1)
    rim = np.count_nonzero(
        np.maximum(abs(unit[0]), abs(unit[1])) > 0.42 + EDGE_EPS
    ) / len(z)
    if 35 <= len(z) <= 1500:
        crest = _sparse_crest(base, axes, xy, z, levels, high, size)
        if crest is not None:
            return crest
    if high > levels[0] + 0.05 and fill < 0.92 and len(z) >= 70:
        vessel = handled(base, axes, xy, z, center @ rot, size, high)
        if vessel is not None:
            return vessel
    section = (
        shoulder_section(unit, z, size, center, high, spacing, fill)
        if high > levels[0] + 0.05
        else None
    )
    density = dense_band(levels)
    height = _roof(unit, z, levels, size, span, shoulder, rim, density[0])
    if height <= 0:
        return None
    shoulder_fit = _shoulder(unit, z, center, size, high)
    if shoulder_fit is not None:
        center, size = shoulder_fit
    elif (
        len(z) < 100
        and size[0] < 2 * high
        and size[1] < 0.45 * size[0]
        and levels[0] < 0.25 * high
        and spacing > 0.055 * size[0]
    ):
        # A sliver of a sparse post can expose only a single wall.
        size[1] = size[0]
        height = np.mean(levels[-3:])
    elif size[0] > 650 and high < 0.29 * size[0]:
        # A flared floor halo around a low flat footprint lacks top support.
        upper_band = uv[:, z > height * 0.7]
        if upper_band.shape[1] > 0.1 * len(z):
            edges = np.sort(upper_band, axis=1)
            k = int(0.004 * edges.shape[1])
            lo, hi = edges[:, k], edges[:, -1 - k]
            if np.min((hi - lo) / size) > 0.70:
                size = hi - lo
                center = (hi + lo) / 2
    elif size[0] > 650 and high > 450:
        # A heavily eroded lower wall leaves a tapered set of observations.
        # Extrapolate the wall towards contact. Use the sampling pitch
        # only where returns along the outside edge are sparse.
        missing = _clamp((0.31 - rim) / 0.17)
        taper = np.maximum(0, 1 - shoulder)
        drop = min(0.30, levels[0] / high)
        growth = size * taper * drop / (0.62 - drop)
        near = np.minimum(0.16 * size, spacing * 3.0)
        # Sparse samples outside the load inflate the support envelope.
        # Look at the spread between extreme points and a supported edge.
        margin = max(1, int(0.01 * order.shape[1]))
        strong = order[:, -1 - margin] - order[:, margin]
        fringe = np.maximum(0, size - strong)
        sparse = np.clip((fringe / size - 0.08) / 0.10, 0.0, 1.0)
        extra = missing * (0.5 * growth + near) * (1 - sparse)
        # When both sides of the short axis fall away before the base,
        # width is limited by the lowermost visible wall.
        aspect = _clamp((0.73 - size[1] / size[0]) / 0.18)
        extra[1] += aspect * min(0.32 * size[1], max(0.6 * drop * high, spacing * 5.5))
        if size[1] > 0.73 * size[0] and spacing > 18:
            extra[1] -= 0.45 * fringe[1]
        if size[1] < 0.54 * size[0] and drop > 0.15:
            extra[1] += 0.35 * drop * high
        size += np.minimum(extra, 0.52 * size)
    elif (
        high < 0.92 * size[0]
        and min(shoulder) > 0.48
        and max(span) < 0.68
        and max(shoulder) < 0.88
        and fill > 0.74
        and levels[len(z) // 2] < 0.67 * high
    ):
        # Only extrapolate the converging sides of a dome when both
        # axes span a substantial part of its base at half height. A
        # narrow stem on a low body has no such continuation.
        drop = min(0.38, levels[0] / high)
        size = size * (1 + (1 - shoulder) * drop / max(0.22, 0.55 - drop))
        height = min(levels[-1], high * 1.04) + 0.04 * high
    elif (
        high > 1.2 * size[0]
        and 0.2 * size[0] < size[1] < 0.81 * size[0]
        and levels[len(z) // 2] < 0.91 * high
        and span[1] < 0.90
    ):
        # The lower side of an upright object often shows only the front
        # arc. Complete the depth towards its cap, preserving the front edge.
        lower = unit[1, z < 0.70 * high]
        shift = unit[1, top].mean() - (lower.mean() if len(lower) else 0)
        if abs(shift) > 0.14:
            extra = min(0.72 * size[1], size[0] - size[1])
            center[1] += 0.5 * np.sign(shift) * extra
            size[1] += extra
            if size[1] > 0.9 * size[0] and fill < 0.9:
                size[:] = max(size) + min(0.065 * size[0], 2.5 * spacing)
    elif high > 0.75 * size[0] and size[1] > 0.3 * size[0] and fill < 0.95:
        circle = _circle(uv, z, center, size, high) if fill < 0.89 else None
        if circle is not None:
            center, size = circle
        if size[1] > 0.68 * size[0] and 0.74 < fill < 0.87 and rim < 0.55:
            size[:] = max(size) + min(0.06 * size[0], 2.5 * spacing)
    elif fill < 0.94:
        size += np.minimum(0.06 * size, 2 * spacing)
    if size[0] < 670 and len(z) >= 100 and high > levels[0] + 1:
        # A sparse silhouette has a halo about one pitch across. A dense
        # edge, in contrast, is sampled on the inside of its boundary.
        halo = _clamp((spacing - 4.0) / 4.0)
        if size[0] == size[1]:
            size += min(0.08 * size[0], spacing) * (0.45 * (1 - halo) - 1.2 * halo)
        elif high < 1.05 * size[0] or fill > 0.91:
            size += np.minimum(0.06 * size, spacing * 1.1) * (1 - 2 * halo)
            if fill > 0.89 and size[1] < 0.91 * size[0]:
                size[1] -= min(0.025 * size[1], 0.75 * spacing) * _clamp(
                    (spacing - 2) / 2
                )
            if fill < 0.91 and high < size[0] and shoulder.max() < 0.94:
                size[0] += spacing * 1.8 * (1 - halo)
    # When a vertical end dominates the observations, trimming by a
    # whole-cloud percentile removes many pitches of the far roof. Keep
    # the supported outer returns and allow one roof pitch beyond them.
    if high > size[0] and rim > 0.70 and min(span) > 0.88:
        sign = np.sign(unit[0].mean())
        along = unit[0] * sign
        if np.count_nonzero(along > 0.40) > 0.70 * len(z):
            back = along[top & (along < 0)]
            if len(back) >= 12:
                pitch = np.sqrt(0.5 * size[0] * size[1] / len(back))
                gap = max(0.0, -0.5 - np.partition(back, 1)[1]) * size[0]
                reach = min(0.22 * size[0], gap + 1.5 * pitch)
                center[0] -= 0.5 * sign * reach
                size[0] += reach
    basis = rot @ axes
    box = Cuboid(tuple(base + center @ basis), tuple(basis[0]), *size, height)
    lip = _rim_height(unit, z, levels, size, fill, spacing)
    if calibration is None or high - levels[0] < 0.05:
        return _bound_surfaces(box, section, lip, base, basis)
    if calibration[-1] == "continuity":
        features = surface_features(
            box,
            unit,
            z,
            levels,
            order,
            fill,
            spacing,
            span,
            shoulder,
            rim,
            center,
            density,
        )
    else:
        features = describe(
            box,
            unit,
            z,
            levels,
            order,
            fill,
            spacing,
            span,
            shoulder,
            rim,
            calibration[-1],
        )
    dims = correct(box, features, calibration)
    # A vertical round body has one diameter. Prefer the shorter estimate
    # when both axes agree, since a noisy flank can inflate the longer one.
    if (
        calibration[-1] == "continuity"
        and 0.70 < fill < 0.90
        and features[3] > 0.90 * max(size)
        and min(size) > 0.82 * max(size)
        and min(dims[:2]) > 0.88 * max(dims[:2])
    ):
        dims[:2] = (2 * min(dims[:2]) + max(dims[:2])) / 3
    corrected = Cuboid(box.base_center_mm, box.length_axis, *dims)
    return _bound_surfaces(corrected, section, lip, base, basis)


def _bound_surfaces(box, section, lip, base, basis):
    if lip > box.height_mm:
        box = Cuboid(
            box.base_center_mm, box.length_axis, box.length_mm, box.width_mm, lip
        )

    # A directly observed radial section limits the amount that a partial
    # wall can reduce the footprint, with or without residual calibration.
    if section is None:
        return box
    center, diameter, top = section
    if diameter <= 1.02 * max(box.length_mm, box.width_mm):
        return box
    return Cuboid(
        tuple(base + center @ basis),
        box.length_axis,
        diameter,
        diameter,
        max(top, box.height_mm),
    )
