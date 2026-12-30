"""Intrinsic summaries of the supported footprint and upper surface."""

import numpy as np

_RESIDUAL = np.array([0.025, 0.15, 0.4, 0.7, 0.95])
_TAIL = np.array(
    [
        0.01,
        0.10,
        0.25,
        0.50,
        0.65,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        0.98,
        0.99,
        0.995,
        0.999,
        1.0,
    ]
)
_INTERIOR = np.array([0.25, 0.50, 0.75, 0.93, 0.99])
_CELL = np.array([0.25, 0.5, 0.8, 0.93, 0.99])
_FLANK = np.array([0.004, 0.012, 0.04, 0.10, 0.25])
_EDGE = np.array([0.003, 0.01, 0.03, 0.075, 0.15, 0.25])
_INNER = np.array([0.35, 0.55, 0.80, 0.95, 0.99])


def _surface(unit, z, q, ref, pitch, tilted):
    n = len(z)
    # Estimate noise and top shape within occupied cells. The local
    # scatter helps distinguish a tilted plane from isolated outliers.
    u, v = np.int32(np.clip((unit + 0.5) * 12, 0, 11))
    cell = u * 12 + v
    counts = np.bincount(cell, minlength=144)
    crest = np.zeros(144, np.float32)
    np.maximum.at(crest, cell, z)
    valid = counts >= max(2, 0.10 * n / 144)
    if not valid.any():
        valid = counts > 0
    supported = np.sort(crest[valid])
    peaks = supported[np.int32(_CELL * (len(supported) - 1) + 0.5)]
    field = crest.reshape(12, 12)
    d = np.concatenate((np.diff(field, axis=0).ravel(), np.diff(field, axis=1).ravel()))
    dz = np.sort(abs(d))
    band = max(0.8, 0.006 * ref + 0.18 * pitch, min(0.055 * ref, 0.42 * (ref - q[8])))
    noise = 0.008 * ref + 0.18 * pitch
    occupancy = counts / n
    layer = z >= q[7] - 2 * band
    picked = cell[layer]
    deviations = (ref - z[layer]) / band
    num = np.bincount(picked, minlength=144)
    den = np.maximum(1, num)
    bias = np.bincount(picked, deviations, minlength=144) / den
    var = (
        np.bincount(picked, deviations * deviations, minlength=144) / den - bias * bias
    )
    good = num >= max(2, 0.045 * n / 144)
    rms = np.sort(np.sqrt(np.maximum(0, var[good])))
    local = np.sort(bias[good])
    if len(rms):
        jitter = rms[np.int32(_CELL * (len(rms) - 1) + 0.5)]
        offsets = local[np.int32(_CELL * (len(local) - 1) + 0.5)]
    else:
        jitter = np.zeros(5)
        offsets = np.zeros(5)
    high_pts = unit[:, layer]
    shift = high_pts.mean(1)
    centered = high_pts - shift[:, None]
    gradient = (centered @ deviations) / max(1, len(deviations))
    grain = np.std(deviations)
    roughness = np.mean(var[good]) if good.any() else 0
    tilt = None
    if tilted:
        # Residuals about the fitted upper layer separate first-order
        # slope from local noise. The ridge handles narrow point sets.
        covariance = np.einsum("ik,jk->ij", centered, centered) / len(deviations)
        slope = np.linalg.solve(covariance + np.eye(2) * 0.002, gradient)
        residual = deviations - slope @ centered
        rq = np.sort(residual)[np.int32((len(deviations) - 1) * _RESIDUAL + 0.5)]
        explained = abs(gradient @ slope) / max(0.001, grain * grain)
        high_cells = (counts > 0) & (crest > 0.92 * ref)
        radius = abs(centered).sum(0) - 0.5
        detail = np.array(
            [
                *rq,
                np.linalg.norm(slope),
                explained,
                abs(radius @ residual) / len(radius),
                np.std(residual),
                np.mean(abs(residual - residual.mean()) < 0.65),
                np.mean(high_cells),
                np.mean((counts > 0) & (crest < 0.45 * ref)),
                np.mean((counts > 0) & (crest < 0.75 * ref)),
                np.sum(occupancy[high_cells]),
            ]
        )
        tilt = (detail, slope, np.diag(covariance), high_pts)
    return (
        peaks,
        dz,
        valid,
        occupancy,
        crest,
        band,
        noise,
        jitter,
        offsets,
        gradient,
        shift,
        grain,
        roughness,
        np.mean(good),
        tilt,
    )


def describe(
    box, unit, z, levels, order, fill, spacing, span, shoulder, rim, profile_name
):
    """Provide shared horizontal profiles and an upper-surface profile."""
    detailed = profile_name != "compact"
    n = len(z)
    size = np.array([box.length_mm, box.width_mm], float)
    height = float(box.height_mm)
    q = levels[np.int32(_TAIL * (n - 1) + 0.5)].astype(float)
    ref = max(1.0, q[-3])
    pitch = max(0.2, spacing)
    k = np.int32((_FLANK if detailed else _EDGE) * (order.shape[1] - 1) + 0.5)
    ext = order[:, -1 - k] - order[:, k]
    cut = int(order.shape[1] * 0.001)
    raw = np.maximum(1, order[:, -1 - cut] - order[:, cut])
    reach = np.abs(unit)
    edge = np.maximum(reach[0], reach[1])
    inner = np.sort(z[edge < 0.30])
    if not detailed:
        return _compact(
            unit,
            z,
            levels,
            q,
            pitch,
            size,
            raw,
            height,
            ref,
            span,
            shoulder,
            rim,
            inner,
            edge,
            reach,
            ext,
            fill,
        )
    # Keep ties in a quantized depth layer together. Frame changes can
    # move equal elevations apart by a few float32 units at working range.
    tolerance = 0.001
    top = z >= q[9] - tolerance
    far = unit[:, z <= q[2] + tolerance]
    near = unit[:, z >= q[5] - tolerance]
    mid = unit[:, z >= q[3] - tolerance]
    apex = unit[:, top]
    mu = unit.mean(1)
    sq = unit * unit
    m2 = sq.mean(1)
    m4 = (sq * sq).mean(1)
    wall = reach > 0.43
    support = np.sum(wall, 1)
    wall_height = (wall @ z) / np.maximum(1, support)
    corr = (unit @ (z - z.mean())) / (n * ref)
    peak_edge = edge[top]
    inner_q = (
        inner[np.int32(_INTERIOR * (len(inner) - 1) + 0.5)]
        if len(inner) > 6
        else q[[2, 3, 5, 9, 11]]
    )
    (
        peaks,
        dz,
        valid,
        occupancy,
        crest,
        band,
        noise,
        jitter,
        offsets,
        gradient,
        shift,
        grain,
        roughness,
        coverage,
        tilt,
    ) = _surface(unit, z, q, ref, pitch, profile_name == "tilt")
    plateau = levels[n // 2 :]
    step = max(1, len(plateau) // 4)
    gap = plateau[step:] - plateau[:-step]
    j = np.argmax(gap <= gap.min() + 0.00025)
    mode = plateau[j + step // 2]
    support_h = np.sort(z[edge > 0.4])
    sides = (
        support_h[np.int32(_INNER * (len(support_h) - 1) + 0.5)]
        if len(support_h)
        else inner_q
    )
    profile = np.vstack(
        (
            np.log(size),
            np.log(size / ref),
            (size - raw) / pitch,
            (size - raw) / size,
            raw / pitch,
            span,
            shoulder,
            np.abs(mu),
            m2,
            m4 / np.maximum(m2 * m2, 0.00001),
            support / n,
            wall_height / ref,
            abs(corr),
            np.ptp(far, axis=1),
            np.ptp(mid, axis=1),
            np.ptp(near, axis=1),
            np.abs(far.mean(1) - mu),
            np.abs(near.mean(1) - mu),
            np.ptp(apex, axis=1),
            np.abs(apex.mean(1) - mu),
            (ext / raw[:, None]).T,
            ((raw[:, None] - ext[:, :3]) / pitch).T,
            abs(gradient),
            abs(shift - mu),
        )
    )
    base = np.array(
        [
            np.log(n),
            np.log(pitch),
            np.log(ref),
            np.log(ref / pitch),
            np.log(band / pitch),
            fill,
            rim,
            len(inner) / n,
            np.mean(np.minimum(reach[0], reach[1]) > 0.35),
            np.mean(reach[0] * reach[1]),
            abs(unit[0] @ unit[1]) / n,
            np.mean(valid),
            occupancy @ occupancy * 144,
            np.mean(z > ref - noise),
            np.mean(z > ref - band * 2),
            np.mean(z > 0.6 * ref),
            np.mean(z > 0.8 * ref),
            np.mean(peak_edge),
            np.std(peak_edge),
            np.mean(peak_edge < 0.33),
            np.mean(dz < noise),
            np.mean(abs(crest - ref) < band * 2),
            dz[132] / band,
            dz[184] / band,
            np.std(z) / ref,
        ]
    )
    common = np.concatenate(
        (
            base,
            q[[0, 2, 3, 5, 8]] / ref,
            (q[[3, 8, 9, 11]] - ref) / band,
            (inner_q[[1, 3]] - ref) / band,
            jitter[:3],
            offsets[:3],
        )
    )
    xw = np.column_stack(
        (np.broadcast_to(common, (2, len(common))), profile.T, profile.T[::-1])
    )
    xh = np.concatenate(
        (
            common,
            (q[6:] - height) / band,
            (inner_q - height) / band,
            (peaks - height) / band,
            (sides - height) / band,
            np.asarray(
                [
                    (mode - height) / band,
                    gap[j] / band,
                    (height - ref) / ref,
                    (height - ref) / band,
                    (q[12] - q[9]) / ref,
                    np.std(levels[int(0.75 * n) :]) / band,
                    np.std(levels[int(0.95 * n) :]) / band,
                    grain,
                    coverage,
                    roughness,
                    np.linalg.norm(gradient),
                    np.linalg.norm(shift),
                ]
            ),
            profile[[1, 5, 6, 8, 10, 12, 16, 19]].ravel(),
        )
    )
    if tilt is not None:
        detail, slope, variance, high_pts = tilt
        # Opposing edge asymmetry at several trimmed cross sections,
        # including how far each side persists up the parcel.
        edge_sum = order[:, k] + order[:, -1 - k]
        drift = 0.5 * abs(edge_sum[:, 1:4] - edge_sum[:, 0:1]) / raw[:, None]
        changes = np.column_stack(
            (
                np.sqrt(np.maximum(0, variance)),
                abs(slope),
                np.ptp(high_pts, axis=1),
                np.mean(abs(high_pts) > 0.42, 1),
                drift,
                abs((unit * sq).mean(1)),
                (sq @ (z - z.mean())) / (n * ref),
                (reach * sq).mean(1),
                abs(variance - m2),
                abs(apex.mean(1)),
            )
        )
        elevations = q[[5, 8, 9, 10, 11, 12, 13]]
        xh = np.concatenate(
            (
                xh,
                detail,
                (elevations - height) / max(0.3, pitch),
                np.diff(elevations) / band,
                (peaks[-1] - peaks[:-1]) / band,
                changes[:, [0, 2, 3, 7, 8]].ravel(),
            )
        )
        xw = np.column_stack(
            (xw, np.broadcast_to(detail, (2, len(detail))), changes, changes[::-1])
        )
    scale = max(1.0, 0.008 * ref + 0.20 * pitch + min(0.035 * ref, 0.33 * (ref - q[9])))
    return xh, xw, np.r_[pitch + 0.014 * size, scale], ref


def _compact(
    unit,
    z,
    levels,
    q,
    pitch,
    size,
    raw,
    height,
    ref,
    span,
    shoulder,
    rim,
    inner,
    edge,
    reach,
    ext,
    fill,
):
    """The shorter profile used by the initial calibrated setting."""
    n = len(z)
    top = z >= 0.955 * ref
    offset = np.abs(unit.mean(1))
    mean2 = np.mean(unit * unit, 1)
    mean4 = np.mean((unit * unit) ** 2, 1)
    spread = np.ptp(unit[:, top], axis=1) if top.any() else np.zeros(2)
    strip = reach > 0.43
    wall = np.sum(strip, 1)
    wall_mean = (strip @ z) / np.maximum(1, wall)
    corr = np.abs(unit @ (z - levels[n // 2])) / (ref * n)
    profile = np.vstack(
        (
            np.log(size),
            np.log(size / height),
            (size - raw) / pitch,
            (size - raw) / size,
            raw / pitch,
            span,
            shoulder,
            spread,
            offset,
            mean2,
            mean4 / np.maximum(mean2**2, 0.00001),
            wall / n,
            wall_mean / ref,
            corr,
            (ext / raw[:, None]).T,
            ((raw[:, None] - ext[:, :3]) / pitch).T,
        )
    )
    common = np.array(
        [
            np.log(n),
            np.log(pitch),
            np.log(height),
            np.log(height / pitch),
            fill,
            rim,
            len(inner) / n,
            np.mean(edge < 0.4),
            np.mean(top),
            np.mean(edge[top] < 0.32) if top.any() else 0.0,
            np.mean(z > 0.6 * ref),
            np.mean(z > 0.8 * ref),
            np.mean(np.minimum(reach[0], reach[1]) > 0.35),
            np.mean(reach[0] * reach[1]),
            abs(unit[0] @ unit[1]) / n,
        ]
    )
    errors = q - height
    band = max(1.0, 0.015 * ref + 0.3 * pitch + min(0.03 * ref, 0.28 * (ref - q[8])))
    vertical = np.concatenate(
        (common, q[:8] / ref, errors[6:] / band, (np.diff(q)[6:]) / band)
    )
    inner_q = (
        inner[np.int32(_INNER * (len(inner) - 1) + 0.5)]
        if len(inner)
        else q[[2, 3, 6, 9, 11]]
    )
    xh = np.concatenate((vertical, (inner_q - height) / band, profile[:15].ravel()))
    xw = np.column_stack(
        (np.broadcast_to(vertical[:32], (2, 32)), profile.T, profile.T[::-1])
    )
    scale = np.r_[0.9 * pitch + 0.016 * size, band]
    return xh, xw, scale, ref


def stack_models(models):
    """Align the residual fits once so one NumPy call can score them all."""
    width = max(len(m[3]) for m in models)
    count = len(models)
    matrix = np.zeros((count, len(models[0][0]), width))
    bias = np.zeros((count, 1, width))
    output = np.zeros((count, width))
    extensions = []
    for j, model in enumerate(models):
        weights, intercept = model[2:4]
        hidden = len(intercept)
        matrix[j, :, :hidden] = weights
        bias[j, 0, :hidden] = intercept
        if len(model) == 6:
            output[j, :hidden] = model[4] / count
        else:
            extensions.append((j, model[4], model[5], model[6] / count))
    mean = np.stack([m[0] for m in models])[:, None, :]
    scale = np.stack([m[1] for m in models])[:, None, :]
    offset = np.mean([m[-1] for m in models])
    return mean, scale, matrix, bias, output, offset, extensions


def _response(x, models):
    mean, scale, matrix, bias, output, offset, extensions = models
    normalized = (x - mean) / scale
    np.clip(normalized, -3.5, 3.5, out=normalized)
    hidden = normalized @ matrix
    hidden += bias
    np.tanh(hidden, out=hidden)
    result = np.einsum("mij,mj->i", hidden, output) + offset
    for j, layer, intercept, projection in extensions:
        values = hidden[j, :, : layer.shape[0]] @ layer + intercept
        result += np.tanh(values) @ projection
    return result[0] if x.ndim == 1 else result


def correct(box, descriptors, models):
    """Bound the physical residuals. Both axes share one horizontal model."""
    xh, xw, scale, ref = descriptors
    gain, hnet, wnet, profile = models
    h = _response(xh, hnet)
    w = _response(xw, wnet)
    dims = np.array([box.length_mm, box.width_mm, box.height_mm], float)
    if profile != "compact":
        # Preserve physical extrapolation above a truncated cap, and
        # limit uncertain corrections to broad, low loads.
        if box.height_mm > 1.036 * ref and h < 0:
            h *= 0.10
        if box.length_mm > 660 and box.height_mm < 0.50 * box.length_mm:
            h *= 0.30
    cap = dims * np.array([0.29, 0.29, 0.2])
    return dims + np.clip(gain * scale * np.array([w[0], w[1], h]), -cap, cap)
