"""Surface continuity and edge support from parcel XYZ and the support plane."""

import cv2
import numpy as np

_TAIL = np.array(
    [
        0.01,
        0.10,
        0.25,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.925,
        0.95,
        0.965,
        0.98,
        0.99,
        0.995,
        0.999,
        1.0,
    ]
)
_EDGE = np.array([0.002, 0.005, 0.01, 0.025, 0.06, 0.12, 0.25, 0.5])
_CELL = np.array([0.1, 0.25, 0.50, 0.70, 0.85, 0.95, 0.985, 1.0])
_GAP = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
_RIM = np.array([0.25, 0.50, 0.75, 0.90, 0.96, 0.99])
_SIDE = np.array([0.002, 0.02, 0.1])


# Treat points on a normalized cell boundary consistently after rotations.
EDGE_EPS = 0.000004


def cell_indices(unit, extent, resolution):
    # Allow two micrometres for rounding of the incoming float32 points.
    # On a narrow axis this matters more than a relative tolerance alone.
    offset = np.maximum(EDGE_EPS, 0.002 / extent)[:, None]
    return np.int32(np.clip((unit + 0.5 + offset) * resolution, 0, resolution - 1))


def dense_band(levels):
    """Elevation and position of the densest band in the upper half."""
    upper = levels[len(levels) // 2 :]
    width = max(1, len(upper) // 4)
    gap = upper[width:] - upper[:-width]
    best = gap.min()
    # Blend near ties over ten micrometres. A hard choice between two
    # quantized layers can flip after a float32 change of coordinates.
    winners = np.flatnonzero(gap - best < 0.01)
    weights = 0.01 - (gap[winners].astype(float) - best)
    weights /= weights.sum()
    return weights @ upper[winners + width // 2], best, (weights @ winners) / len(upper)


def _ordered(v, q):
    return v[np.int32((len(v) - 1) * q + 0.5)]


def _fraction_above(values, threshold):
    """Treat a four-micrometre transition as fractional point support."""
    margin = values - threshold
    np.clip(margin, -0.002, 0.002, out=margin)
    return 0.5 + margin.sum(dtype=float) / (0.004 * margin.size)


def _step_profile(unit, raw, z, ref, pitch):
    # Distances and normal derivatives in 3D. Neither the absolute position
    # nor the direction of sampling in the support plane is retained.
    step = 1 + len(z) // 1250
    dz = np.diff(z)
    dx, dy = (unit[:, 1::step] - unit[:, :-1:step]) * raw[:, None]
    dh = np.abs(dz[::step])
    dd = np.sqrt(dx * dx + dy * dy)
    dist = np.maximum(0.02, np.sqrt(dd * dd + dh * dh))
    gap = np.abs(dz[1::step] - dz[:-1:step])
    j = np.int32(_GAP * (len(dist) - 1) + 0.5)
    ds = np.sort(dist)[j]
    asp = np.sort(dh / dist)[j]
    qh = np.sort(dh)[j]
    qg = _ordered(np.sort(gap), _GAP)
    rel = ds[2] / pitch
    s = max(0.1, ds[2])
    m = len(dist)
    return np.concatenate(
        (
            np.log1p(ds),
            np.log1p(qh),
            np.log1p(qg),
            asp,
            np.log1p(qh / s),
            [
                rel,
                np.count_nonzero(dist > 3 * s) / m,
                1 - _fraction_above(dist, 0.5 * s),
                np.count_nonzero(dh < 0.1 * s) / m,
                np.count_nonzero(gap < 0.15 * s) / len(gap),
                np.count_nonzero(gap < 0.03 * s) / len(gap),
                1 - _fraction_above(dh, 0.02 * s),
                np.count_nonzero(dh > ref * 0.1) / m,
                np.count_nonzero(dh > 0.8 * dist) / m,
            ],
        )
    )


def _layer(unit, sel):
    u = np.take(unit, np.flatnonzero(sel), axis=1)
    n = u.shape[1]
    if not n:
        return np.zeros((2, 9))
    u.sort(axis=1)
    k = np.int32((n - 1) * _SIDE + 0.5)
    a = u[:, k]
    b = u[:, -1 - k]
    mu = u.sum(1) / n
    result = np.empty((2, 9))
    result[:, :3] = b - a
    result[:, 3:6] = abs(a + b)
    result[:, 6] = abs(mu)
    result[:, 7] = np.maximum(0, (u * u).sum(1) / n - mu * mu) ** 0.5
    result[:, 8] = (abs(u) > 0.4 + EDGE_EPS).sum(1) / n
    return result


def _cell_profile(indices, z, high_sel, zupper, ref, band, noise, inside_tip):
    n = len(z)
    u, v = indices
    cells = u * 12 + v
    counts = np.bincount(cells, minlength=144)
    crest = np.zeros(144, np.float32)
    np.maximum.at(crest, cells, z)
    field = crest.reshape(12, 12)
    med = cv2.medianBlur(field, 3)
    safe = cv2.erode(field, None)
    peak = cv2.dilate(field, None)
    supported = counts >= max(2, 0.12 * n / 144)
    if not supported.any():
        supported = counts > 0
    qm = _ordered(np.sort(crest[supported]), _CELL)
    qmed = _ordered(np.sort(med.ravel()), _CELL)
    qsafe = _ordered(np.sort(safe.ravel()), _CELL)
    where = cells[high_sel]
    num = np.bincount(where, minlength=144)
    den = np.maximum(1, num)
    bias = np.bincount(where, zupper, minlength=144) / den
    var = np.bincount(where, zupper * zupper, minlength=144) / den - bias * bias
    good = num >= max(2, 0.05 * n / 144)
    local = np.zeros(6)
    jitter = np.zeros(6)
    if good.any():
        local = _ordered(np.sort(bias[good]), _GAP)
        jitter = _ordered(np.sort(np.maximum(0, var[good]) ** 0.5), _GAP)
    occupancy = np.array(
        [
            np.count_nonzero(crest > 0) / 144,
            np.count_nonzero(supported) / 144,
            np.count_nonzero(good) / 144,
            np.count_nonzero(crest > ref - noise) / 144,
            _fraction_above(crest, ref - inside_tip),
            _fraction_above(safe, ref - inside_tip),
            _fraction_above(med, ref - inside_tip),
            1 - _fraction_above(np.abs(field - med), noise),
            np.count_nonzero(peak - safe < band) / 144,
        ]
    )
    return occupancy, local, jitter, qm, qmed, qsafe


def surface_features(
    box, unit, z, levels, order, fill, spacing, span, shoulder, rim, center, density
):
    """Measure surface noise, slope, crest shape and edge movement with height."""
    n = len(z)
    sz = np.array([box.length_mm, box.width_mm])
    height = float(box.height_mm)
    q = _ordered(levels, _TAIL).astype(float)
    ref = max(q[-3], 1.0)
    pitch = max(0.2, spacing)
    noise = max(0.6, 0.0065 * ref + 0.18 * pitch)
    band = max(0.75, noise, min(0.09 * ref, 0.50 * (ref - q[9])))
    tip = max(0.8, ref - q[11], 0.004 * ref)
    k = int(0.001 * order.shape[1])
    raw = np.maximum(1.0, order[:, -k - 1] - order[:, k])
    origin = (order[:, -k - 1] + order[:, k]) * 0.5
    grain = _step_profile(unit, raw, z, ref, pitch)
    reach = abs(unit)
    edge = np.maximum(reach[0], reach[1])
    top = z >= q[11] - 0.001
    upper = z > 0.8 * ref
    floor = z < 0.5 * ref
    mode, thickness, position = density
    inner = (
        levels
        if np.count_nonzero(edge < 0.30 - EDGE_EPS) < 5
        else np.sort(z[edge < 0.30 - EDGE_EPS])
    )
    outside = (
        levels
        if np.count_nonzero(edge > 0.40 + EDGE_EPS) < 5
        else np.sort(z[edge > 0.40 + EDGE_EPS])
    )
    qi = _ordered(inner, _RIM)
    qo = _ordered(outside, _RIM)
    high_sel = z >= q[8] - band * 2 - 0.001
    high_points = np.take(unit, np.flatnonzero(high_sel), axis=1)
    zupper = (z[high_sel] - ref) / band
    # The tip interval often ends exactly at a quantile. Treat ties as
    # a single layer despite rounding in the local float32 coordinates.
    inside_tip = tip - 0.0025
    # A return can round to either side of a grid line after the cloud
    # changes frame. Evaluate both sides of the rounding interval only
    # when the ambiguity changes at least one cell assignment.
    pixels = (unit + 0.5 + EDGE_EPS) * 12
    radius = np.float32(0.001 * 12) / raw[:, None]
    left = np.int32(np.clip(pixels - radius, 0, 11))
    right = np.int32(np.clip(pixels + radius, 0, 11))
    args = (z, high_sel, zupper, ref, band, noise, inside_tip)
    profile = _cell_profile(right, *args)
    if not np.array_equal(left, right):
        # Linear interpolation over a one-micrometre rounding radius
        # keeps a point entering the interval from changing a full cell.
        axis, point = np.nonzero(left != right)
        gap = pixels[axis, point] - right[axis, point]
        weight = float(np.clip(0.5 - 0.5 * (gap / radius[axis, 0]).mean(), 0, 1))
        other = _cell_profile(left, *args)
        profile = tuple(a + weight * (b - a) for a, b in zip(profile, other))
    occupancy, local, jitter, qm, qmed, qsafe = profile
    center_upper = high_points - high_points.sum(1, keepdims=True) / len(zupper)
    cov = np.einsum("ij,kj->ik", center_upper, center_upper) / len(zupper)
    slope = np.linalg.solve(
        cov + 0.001 * np.eye(2), (center_upper @ zupper) / len(zupper)
    )
    flat = zupper - slope @ center_upper
    plateau = _ordered(np.sort(flat), _GAP)
    top_edge = edge[top]
    edge_mean, edge_std = cv2.meanStdDev(top_edge)
    ratio = (q - height) / band
    common = np.concatenate(
        (
            np.log([n, pitch, ref, ref / pitch, band / pitch, tip / noise]),
            [
                fill,
                rim,
                np.count_nonzero(edge < 0.30 - EDGE_EPS) / n,
                np.count_nonzero(np.minimum(reach[0], reach[1]) > 0.35) / n,
                edge_mean[0, 0],
                edge_std[0, 0],
                np.count_nonzero(top_edge > 0.4 + EDGE_EPS) / len(top_edge),
                cv2.meanStdDev(z)[1][0, 0] / ref,
                np.count_nonzero(floor) / n,
                np.count_nonzero(upper) / n,
                *occupancy,
                np.count_nonzero(abs(z - mode) < noise) / n,
                (mode - height) / band,
                thickness / noise,
                position,
            ],
            q[[0, 2, 4, 6, 9, 11]] / ref,
            ratio[[4, 9, 11, 13, 15]],
            local[1:4],
            jitter[1:4],
            grain,
        )
    )
    a = _layer(unit, z < 0.60 * ref)
    b = _layer(unit, z >= 0.65 * ref)
    c = _layer(unit, z >= 0.90 * ref)
    d = _layer(unit, z >= 0.97 * ref)
    k = np.int32(_EDGE * (order.shape[1] - 1) + 0.5)
    lo, hi = order[:, k], order[:, -1 - k]
    extent = hi - lo
    drift = abs((hi + lo) * 0.5 - origin[:, None])
    walls = reach > 0.41 + EDGE_EPS
    rim_count = walls.sum(1)
    wall_h = (walls @ z) / np.maximum(1, rim_count)
    sq = unit * unit
    dev = z - z.mean()
    apex = unit[:, top]
    center_xy = unit.sum(1) / n
    average = abs(center_xy)
    moment2 = sq.sum(1) / n
    profile = np.column_stack(
        (
            np.log(sz),
            np.log(sz / ref),
            sz / pitch,
            (sz - raw) / pitch,
            (sz - raw) / raw,
            span,
            shoulder,
            (sz[:, None] - extent[:, :5]) / pitch,
            extent / raw[:, None],
            drift[:, 1:6] / raw[:, None],
            average,
            moment2,
            abs((unit * sq).sum(1)) / n,
            (sq * sq).sum(1) / n,
            abs(unit @ dev) / (n * ref),
            (sq @ dev) / (n * ref),
            (reach > 0.47 + EDGE_EPS).sum(1) / n,
            rim_count / n,
            wall_h / ref,
            abs(apex.mean(1)),
            np.ptp(apex, axis=1),
            (walls & (reach[::-1] > 0.35)).sum(1) / n,
            (walls & upper).sum(1) / n,
            (walls & floor).sum(1) / n,
            abs(slope),
            abs(center - origin) / pitch,
            a,
            b,
            c,
            d,
        )
    )
    xw = np.column_stack(
        (np.broadcast_to(common, (2, len(common))), profile, profile[::-1])
    )
    xh = np.concatenate(
        (
            common,
            ratio[7:],
            np.diff(q[7:]) / band,
            (qi - height) / band,
            (qo - height) / band,
            (qm[1:] - height) / band,
            (qmed[3:] - height) / band,
            (qsafe[4:] - height) / band,
            (q[9:] - ref) / tip,
            (q[11:] - height) / pitch,
            [
                cv2.meanStdDev(zupper)[1][0, 0],
                cv2.meanStdDev(flat)[1][0, 0],
                np.linalg.norm(slope),
                np.count_nonzero(abs(flat) < 0.5) / len(flat),
            ],
            plateau,
            [
                np.count_nonzero(abs(z - ref) < noise) / n,
                np.count_nonzero(abs(z - ref) < inside_tip) / n,
                np.count_nonzero(z >= 0.96 * ref) / n,
            ],
            np.log(sz / ref),
            span,
            shoulder,
            average,
            abs(slope),
            np.sqrt(np.maximum(0, moment2 - center_xy * center_xy)),
            b[:, [0, 3, 7]].ravel(),
            c[:, [0, 3, 7]].ravel(),
            d[:, [0, 3, 7]].ravel(),
        )
    )
    sh = max(0.8, 0.008 * ref + 0.20 * pitch + min(0.035 * ref, 0.33 * tip))
    sw = pitch + 0.014 * sz
    return xh, xw, np.array([sw[0], sw[1], sh]), ref
