"""Range-adaptive support islands and image evidence for the supplied-plane Runner."""

from itertools import chain

import cv2
import numpy as np

from ..callbacks import CandidateResult, Scene, Segment, project_points
from .coherence import compare
from .outlines import outlines, reflective_strip
from .support import expand


def _axes(normal):
    axis = np.eye(3, dtype=np.float32)[np.argmin(abs(normal))]
    axis -= normal * (normal @ axis)
    axis /= np.linalg.norm(axis)
    return np.array([axis, np.cross(normal, axis)])


def _grid(xy, pitch, support, bins):
    # A finite local grid bounds the cost of distant and invalid projections.
    sample = np.sort(xy[::12].T, axis=1)
    center = sample[:, sample.shape[1] // 2, None]
    u, v = ((xy.T.copy() - center) / pitch + bins / 2).astype(np.int32)
    pixel = np.where(
        (u > 0) & (v > 0) & (u < bins - 1) & (v < bins - 1), v * bins + u, 0
    )
    grid = (
        np.bincount(pixel, minlength=bins * bins).reshape(bins, bins).astype(np.float32)
    )
    grid[0, 0] = 0
    local = cv2.boxFilter(grid, -1, (3, 3), normalize=False)
    mask = ((grid > 0) & (local >= support)).astype(np.uint8)
    if pitch < 7 or len(xy) < 800:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, None)
    _, labels = cv2.connectedComponents(mask)
    labels[0, 0] = 0
    return labels.ravel()[pixel]


def _split(rows, xy, h, minimum, level):
    if len(rows) < 2 * minimum:
        return (rows,)
    points = xy[rows]
    _, (a, b), angle = cv2.minAreaRect(points)
    if max(a, b) < 1.48 * max(1, min(a, b)):
        return (rows,)
    t = np.deg2rad(angle + 90 * (b > a))
    x = points @ np.float32([np.cos(t), np.sin(t)])
    u = np.int32((x - x.min()) * (31.999 / max(1, np.ptp(x))))
    z = h[rows]
    peak = np.zeros(32, np.float32)
    np.maximum.at(peak, u, z)
    top = np.sort(peak)[26]
    if top < 1:
        return (rows,)
    counts = np.bincount(u[z > top * 0.4], minlength=32)
    smooth = np.convolve(peak / top, [0.25, 0.5, 0.25], "same")
    mid = np.arange(6, 26)
    left, right = smooth[mid - 4], smooth[mid + 4]
    step = abs(left - right)
    valley = np.minimum(left, right) - smooth[mid]
    density = np.convolve(counts, [0.3, 0.4, 0.3], "same")[mid] / (counts.mean() + 0.01)
    score = step + 0.85 * valley - 0.32 * density
    score[np.minimum(left, right) < 0.32] = -1
    k = mid[score.argmax()]
    # A corner-to-corner pair can produce a density saddle across most
    # of the central stripe without a large drop in the crest.
    is_valley = (mid >= 9) & (mid <= 22) & (density < 0.44)
    split = np.minimum(left, right) - smooth[mid] - 0.15 * density
    split[~is_valley] = -1
    if (
        level == 2
        and split.max() > 0.105
        and max(a, b) > 1.78 * min(a, b)
        and top < min(a, b)
    ):
        k = mid[split.argmax()]
    elif score.max() < 0.33:
        # A discontinuity can separate two packed level surfaces with no gap.
        change = abs(np.diff(smooth))
        k = 8 + change[8:24].argmax()
        if (
            change[k] < 0.10
            or abs(smooth[k - 3] - smooth[k + 3]) < 0.19
            or np.ptp(smooth[2 : k - 2]) > 0.11
            or np.ptp(smooth[k + 3 : 30]) > 0.11
            or top < 0.72 * min(a, b)
        ):
            return (rows,)
    first = u <= k
    if min(first.sum(), len(rows) - first.sum()) < minimum:
        return (rows,)
    return rows[first], rows[~first]


_ANGLES = np.arange(32) * np.pi / 16
_DIRS = np.float32(np.c_[np.sin(_ANGLES), np.cos(_ANGLES)])
_COS = np.maximum(0.05, _DIRS @ _DIRS.T)
_STEPS = np.linspace(0.55, 1.47, 21, dtype=np.float32)[None, :, None]


def _outline(uv, image):
    """Fraction of radial scans with a visible transition at the support hull."""
    lo, hi = np.sort(uv.T, axis=1)[:, [len(uv) // 100, -1 - len(uv) // 100]].T
    center = (hi + lo) / 2
    radius = np.maximum(1, (hi - lo) / 2)
    projections = _DIRS @ ((uv - center) / radius).T
    k = len(uv) - 1 - len(uv) // 50
    limit = np.partition(projections, k)[:, k]
    reach = np.min(np.maximum(0.1, limit) / _COS, axis=1)
    rays = (_DIRS * radius * reach[:, None])[:, None, :]
    strip = cv2.remap(
        image,
        center + rays * _STEPS,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    values = strip.reshape(32, 21, -1).astype(np.float32)
    contrast = np.max(abs(values[:, 5:] - values[:, :-5]), axis=(1, 2))
    return np.mean(contrast > max(10, min(22, 0.36 * np.sort(contrast)[24])))


def _striped(uv, image):
    x, y, w, h = cv2.boundingRect(uv)
    extent = max(4, w, h)
    scale = extent / 28
    tile = cv2.warpAffine(
        image,
        np.float32(
            [[scale, 0, x + w / 2 - scale * 24], [0, scale, y + h / 2 - scale * 24]]
        ),
        (48, 48),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if tile.ndim == 3:
        tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(tile, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(tile, cv2.CV_32F, 0, 1)
    a, b, d = (float(np.sum(p * q)) for p, q in ((gx, gx), (gy, gy), (gx, gy)))
    if a + b < 1e6 or a * b - d * d > 0.09 * (a + b) ** 2:
        return False
    profile = tile[10:38].mean(0) if a > b else tile[:, 10:38].mean(1)
    signal = np.diff(profile)
    corr = np.correlate(signal, signal, "full")[len(signal) - 1 :]
    return corr[0] > 100 and np.max(corr[4:19] + corr[8:38:2]) > 0.72 * corr[0]


def _views(points, views):
    """Measure silhouette, texture and occlusion cues in three calibrated views."""
    pts = points[:: max(1, len(points) // 144)]
    evidence = []
    for view in views[:3]:
        uv = np.float32(project_points(pts, view)[:, :2])
        if not np.isfinite(uv).all():
            continue
        coords = uv / view.image.shape[1::-1]
        margins = np.minimum(coords, 1 - coords).min(1)
        if margins.max() < 0:
            continue
        values = cv2.remap(
            view.image,
            uv[:, None],
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(len(uv), -1)
        variation = np.std(values, axis=0).mean()
        coverage = _outline(uv, view.image)
        stripe = _striped(uv, view.image) if len(points) < 800 else False
        evidence.append(
            (margins.min(), np.mean(margins < 0.03), coverage, variation, stripe)
        )
    if not evidence:
        return np.zeros(13)
    m, b, c, v, r = np.asarray(evidence).T
    return np.array(
        [
            min(m),
            max(m),
            m.mean(),
            max(b),
            b.mean(),
            min(c),
            max(c),
            c.mean(),
            np.log1p(v.min()),
            np.log1p(v.max()),
            np.log1p(v.mean()),
            np.mean(r),
            len(evidence),
        ]
    )


def _seam(scene, plane_axes, xy, high):
    """Look for a narrow dark joint over the central width of two level lids."""
    rect = cv2.minAreaRect(xy)
    (a, b), theta = rect[1:]
    if not 2.0 < max(a, b) / max(1, min(a, b)) < 3.6 or high > min(a, b) * 1.3:
        return None
    t = np.deg2rad(theta + 90 * (b > a))
    c, s = np.cos(t), np.sin(t)
    rot = np.array([[c, s], [-s, c]])
    uv = xy @ rot.T
    corners = np.float32([[0, 0.12], [1, 0.12], [1, 0.88], [0, 0.88]]) * np.ptp(
        uv, axis=0
    ) + uv.min(0)
    world = corners @ rot @ plane_axes + (high - scene.plane.offset_mm) * np.asarray(
        scene.plane.normal
    )
    joint = None
    for v in scene.views[:3]:
        coords = np.float32(project_points(world, v)[:, :2])
        if not np.isfinite(coords).all():
            continue
        matrix = cv2.getPerspectiveTransform(
            coords, np.float32([[0, 0], [160, 0], [160, 18], [0, 18]])
        )
        tile = cv2.warpPerspective(v.image, matrix, (160, 18))
        if tile.ndim == 3:
            tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        score = (
            np.minimum(tile[:, 36:114], tile[:, 46:124]).astype(np.int16)
            - tile[:, 41:119]
        )
        contrast = np.partition(score, 4, axis=0)[4]
        pos = np.argmax(contrast)
        if contrast[pos] < 28:
            continue
        if joint is not None and abs(pos - joint) <= 4:
            return (
                uv[:, 0]
                < uv[:, 0].min() + np.ptp(uv[:, 0]) * (41 + (pos + joint) * 0.5) / 160
            )
        joint = pos
    return None


def _evidence(points, heights, pixels, range_mm, population):
    """Dimensionless shape and image support at one segmentation scale."""
    n = len(heights)
    hull = cv2.convexHull(points)
    _, (a, b), _ = cv2.minAreaRect(hull)
    length, width = max(1, max(a, b)), max(1, min(a, b))
    fill = cv2.contourArea(hull) / (length * width)
    q = np.sort(heights)
    low, median, upper, peak = q[n // 10], q[n // 2], q[int(0.9 * n)], q[int(0.99 * n)]
    xy = pixels.T.copy()
    lo = xy.min(1)
    span = np.maximum(1e-5, xy.max(1) - lo)
    margin = np.minimum(lo, 1 - lo - span)
    radius = abs(lo + 0.5 * span - 0.5)
    uv = (xy - lo[:, None]) / span[:, None]
    u, v = np.minimum(7, np.int32(uv * 8))
    count = np.bincount(u + 8 * v, minlength=64)
    density = n / max(1.0, population * span[0] * span[1])
    top = heights >= 0.8 * peak
    high_extent = np.ptp(uv[:, top], axis=1)
    dist = np.mean(range_mm)
    scale = dist / np.sqrt(population)
    features = [
        np.log(n),
        np.log(length / width),
        np.log(length / peak),
        np.log(peak / dist),
        np.log(length / dist),
        fill,
        np.log(span[0] * span[1]),
        np.log(density),
        np.log(span[0] / span[1]),
        *margin,
        *(margin / span),
        *radius,
        min(margin),
        min(margin / span),
        max(radius),
        (peak - upper) / peak,
        median / peak,
        low / peak,
        np.std(heights) / peak,
        np.ptp(range_mm) / dist,
        np.log(length * width / (n * scale**2)),
        np.log(peak / scale),
        np.log(length / scale),
        np.log(length * width),
        np.count_nonzero(count) / 64,
        np.count_nonzero(count > n / 256) / 64,
        np.count_nonzero(count > n / 32) / 64,
        np.std(count) * 64 / n,
        np.max(count) * 64 / n,
        np.mean(np.maximum(abs(uv[0] - 0.5), abs(uv[1] - 0.5)) > 0.48),
        *abs(uv.mean(1) - 0.5),
        *np.std(uv, 1),
        *high_extent,
        top.mean(),
        np.max(np.diff(q)) / peak,
        (q[-1] - q[int(0.95 * n)]) / peak,
    ]
    return np.asarray(features, dtype=float)


def _poles(view, plane):
    """Back-project narrow dark contours aligned with the plane normal."""
    mat = np.asarray(view.scene_to_camera_mm)
    camera = mat[:3, :3]
    intr = np.asarray(view.intrinsics)
    eye = -camera.T @ mat[:3, 3]
    normal = np.asarray(plane.normal)
    height = eye @ normal + plane.offset_mm
    matrix = intr @ camera
    inv = np.linalg.inv(matrix)
    vanish = matrix @ normal
    image = view.image
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    threshold = np.clip(np.median(image[::20, ::20]) * 0.285, 22, 65)
    outlines, _ = cv2.findContours(
        np.uint8(image < threshold), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    for outline in outlines:
        x, y, w, h = cv2.boundingRect(outline)
        if (
            min(x, y, image.shape[0] - y - h, image.shape[1] - x - w) < 5
            or max(w, h) > min(image.shape) * 0.28
            or min(w, h) < 4
            or len(outline) < 30
        ):
            continue
        pos = np.array([x + w * 0.5, y + h * 0.5])
        d = vanish[:2] - vanish[2] * pos
        d /= np.linalg.norm(d)
        along, across = (outline[:, 0] - pos).T
        a = along * d[0] + across * d[1]
        b = across * d[0] - along * d[1]
        q1, q2 = np.percentile(b, [5, 95])
        length = a.max() - a.min()
        width = q2 - q1
        if (
            width < 4
            or not 1.65 < length / width < 12
            or cv2.contourArea(outline) < 0.42 * width * length
        ):
            continue
        uv = (
            pos
            + (a.min() + width * 0.42) * d
            + 0.5 * (q2 + q1) * np.array([-d[1], d[0]])
        )
        ray = inv @ np.r_[uv, 1]
        t = -height / (ray @ normal)
        if t < 1:
            continue
        radius = 0.43 * width * t / intr[0, 0]
        if radius < 0.002 * height or radius > 0.04 * height:
            continue
        yield eye + ray * t, radius


def _slender(scene):
    """Require two views to locate the same foot and real depth above it."""
    contacts = []
    for view in scene.views[:3]:
        proposals = list(_poles(view, scene.plane))
        for base, radius in proposals:
            for other, r in contacts:
                if abs(radius - r) > 0.3 * r or np.linalg.norm(base - other) > 0.6 * r:
                    continue
                xyz = scene.cloud.xyz_mm
                z = xyz @ np.float32(scene.plane.normal) + scene.plane.offset_mm
                rows = np.flatnonzero(z > max(0.7, min(radius, r) * 0.24))
                if len(rows) < 8:
                    return
                offset = xyz[rows] - (base + other) / 2
                d2 = np.sum(offset**2, axis=1) - z[rows] ** 2
                keep = rows[d2 < (1.04 * min(r, radius)) ** 2]
                if len(keep) >= 8 and np.sum(z[keep] > r) >= 4:
                    return keep.astype(np.int32)
        contacts.extend(proposals)


def _interior_lid(scene, points, ix, heights, margin):
    """Check whether only a fringe below a complete lid touches the image."""
    if len(ix) < 350 or len(scene.views) < 3:
        return None
    h = heights[ix]
    q = np.sort(h)
    high = q[int(0.95 * len(q))]
    if q[len(q) // 5] < 0.8 * high:
        return None
    lid = ix[h > 0.76 * high]
    if margin[lid].min() < 0.010:
        return None
    evidence = _views(np.take(points, lid, axis=0), scene.views)
    if (
        evidence[0] > 0.01
        and evidence[5] > 0.78
        and evidence[11] == 0
        and evidence[12] == 3
    ):
        return lid
    return None


def _regions(scene, sample_count):
    """Emit (level, original row indices, features) for plausible islands.

    Between levels the row indices are None and the third field is the
    primary mask population. A region with no features is clipped, except
    for level -1, a sparse post already checked in multiple images.
    """
    xyz = scene.cloud.xyz_mm
    normal = np.float32(scene.plane.normal)
    offset = scene.plane.offset_mm
    stride = (len(xyz) // sample_count) | 1
    heights = xyz[::stride] @ normal + offset
    rows = np.flatnonzero(heights > 5.5).astype(np.int32)
    if len(rows) < 120 and stride > 1:
        stride = 1
        heights = xyz @ normal + offset
        rows = np.flatnonzero(heights > 5.5).astype(np.int32)
    if 4 <= len(rows) < 180 and stride == 1:
        post = _slender(scene)
        if post is not None:
            yield -1, post, None
            return
    if len(rows) < 10:
        return
    h = heights[rows]
    rows *= stride
    p = np.take(xyz, rows, axis=0)
    axes = _axes(normal)
    # A three-channel transform is vectorized by OpenCV. Keep the two
    # planar coordinates and avoid a dense copy of the input cloud.
    basis = np.vstack((axes, normal))
    flat = cv2.transform(p[:, None, :], basis)[:, 0]
    xy = np.ascontiguousarray(flat[:, :2])
    view = next(v for v in scene.views if v.role == "color")
    height, width = view.image.shape[:2]
    k = view.intrinsics
    camera = cv2.transform(p[:, None, :], np.float32(view.scene_to_camera_mm)[:3])[:, 0]
    depth = np.ascontiguousarray(camera[:, 2])
    z = np.maximum(1, depth)
    u = (camera[:, 0] * k[0][0] / z + k[0][2]) / width
    v = (camera[:, 1] * k[1][1] / z + k[1][2]) / height
    margin = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    mass = len(rows)
    for level, (bins, count, ratio, fraction, cap, minimum) in enumerate(
        (
            (122, 6, 0.013, 0.25, 0.053, 36),
            (78, 7, 0.008, 0.11, 0.026, 26),
            (151, 8, 0.025, 0.49, 0.14, 32),
            (21, 8, 0.019, 0.20, 0.25, 22),
            (180, 5, 0.022, 0.64, 0.24, 13),
            (144, 3, 0.005, 0.05, 0.25, 16),
        )
    ):
        if level:
            yield level, None, mass
        active = (depth > 1) & (h > z * (ratio + z * 2e-6))
        if np.count_nonzero(active) < minimum:
            continue
        high = h[active]
        rank = int(0.9 * len(high))
        high.partition(rank)
        cutoff = high[rank] * fraction
        keep = np.flatnonzero(active & (h > np.minimum(cap * z, cutoff)))
        if len(keep) < minimum:
            continue
        if not level:
            mass = len(keep)
        distance = z[keep]
        q = len(keep) // 3
        distance.partition(q)
        pitch = max(1.0, distance[q] * width / (k[0][0] * bins))
        groups = _grid(np.take(xy, keep, axis=0), pitch, count, 2 * bins)
        sizes = np.bincount(groups)
        minimum = max(
            minimum,
            min(170, int((0.04 if level < 3 else 0.01) * sizes[1:].max(initial=0))),
        )
        for j in np.flatnonzero(sizes[1:] >= minimum) + 1:
            ix = keep[groups == j]
            border = margin[ix]
            near_border = np.count_nonzero(border < 0.016)
            if near_border > 0.005 * len(ix) or (
                border.min() < 0.032
                and max(abs(u[ix].mean() - 0.5), abs(v[ix].mean() - 0.5)) > 0.26
            ):
                if level:
                    continue
                lid = (
                    _interior_lid(scene, p, ix, h, margin)
                    if near_border < 0.04 * len(ix)
                    else None
                )
                if lid is None:
                    yield level, rows[ix], None
                    continue
                ix = lid
            hs = np.sort(h[ix])
            gaps = np.flatnonzero(np.diff(hs) > max(28, 4 * pitch))
            gaps = gaps[gaps > 0.6 * len(ix)]
            if len(gaps) and level != 3:
                ix = ix[h[ix] <= hs[gaps[0]]]
            parts = (ix,) if level in (3, 5) else _split(ix, xy, h, minimum, level)
            if len(parts) == 1 and level < 2 and len(ix) > 350:
                seam = _seam(scene, axes, xy[ix], hs[int(0.94 * len(hs))])
                if seam is not None and minimum <= seam.sum() <= len(ix) - minimum:
                    parts = ix[seam], ix[~seam]
            for part in parts:
                if len(part) < 10:
                    continue
                features = _evidence(
                    np.take(xy, part, axis=0),
                    h[part],
                    np.column_stack((u[part], v[part])),
                    z[part],
                    len(heights),
                )
                yield level, rows[part], features


def _score(features, network):
    mean, scale, matrix, bias, output, intercept = network
    standardized = np.clip((features - mean) / scale, -3.5, 3.5)
    logit = np.tanh(standardized @ matrix + bias) @ output + intercept[0]
    return float(1 / (1 + np.exp(-logit)))


def _select(proposals, n):
    if not proposals:
        return
    if len(proposals) == 1:
        yield proposals[0][1]
        return
    owner = np.zeros(n, np.int32)
    sizes = [0]
    for _score, rows in sorted(proposals, key=lambda x: -x[0]):
        overlaps = np.bincount(owner[rows])
        if any(
            c > 0.28 * min(len(rows), sizes[k]) for k, c in enumerate(overlaps) if k
        ):
            continue
        owner[rows] = len(sizes)
        sizes.append(len(rows))
        yield rows


def _outlined(scene, sample_count):
    pl = scene.plane
    xyz = scene.cloud.xyz_mm
    normal = np.float32(pl.normal)
    axes = _axes(normal)
    view = next(v for v in scene.views if v.role == "color")
    step = len(xyz) // sample_count | 1
    for rows, info in outlines(scene, sample_count):
        pts = xyz[rows]
        h = pts @ normal + pl.offset_mm
        uv = project_points(pts, view)
        pix = np.float32(uv[:, :2] / view.image.shape[1::-1])
        if not np.isfinite(uv).all() or uv[:, 2].min() < 1:
            continue
        f = _evidence(pts @ axes.T, h, pix, np.float32(uv[:, 2]), len(xyz[::step]))
        yield rows, np.concatenate((f, _views(pts, scene.views), info))


def _isolated(regions, model):
    """Stop when clipped surroundings leave only supported interior islands.

    Buffer the first grid so ambiguous scenes can resume the same search
    without a second projection or a change to the original sampling pitch.
    """
    primary = []
    clipped = 0
    mass = 0
    for level, rows, features in regions:
        primary.append((level, rows, features))
        if rows is None:
            mass = features
            break
        if features is None:
            clipped += len(rows)
    if not mass or clipped < 0.76 * mass:
        return primary, None
    results = []
    best = 0.0
    support = clipped
    for _, rows, f in primary[:-1]:
        if f is None:
            results.append(CandidateResult(Segment(rows), "partially_visible"))
            continue
        # The depth footprint lies well inside the image. Require a solid
        # upper surface and enough high points to support the entire island.
        if len(rows) < 200 or f[15] < 0.10 or f[5] < 0.70 or f[19] < 0.53:
            return primary, None
        score = _score(f, model)
        if score < 0.18:
            return primary, None
        best = max(score, best)
        support += len(rows)
        results.append(CandidateResult(Segment(rows), "eligible"))
    if support > 0.84 * mass and best > 0.90:
        return primary, results
    return primary, None


def _silhouette_priority(accepted, level, n, score, vote, f):
    """Check three-view agreement before suppressing overlapping proposals."""
    aspect, reach = f[1:3]  # log length/width and log length/height
    fill, margin, eccentricity = f[5], f[15], f[17]
    occupancy, upper = f[28], f[39]
    border, outline, striped = f[42], f[49], f[53]
    # Thin, low rails along the side of a conveyor can have very strong
    # interior support. Also check for a clipped face in the other cameras.
    rail = aspect > 2.5 and reach > 1.65 and eccentricity > 0.18 and margin < 0.16
    clipped = eccentricity > 0.24 and margin < 0.08 and border < 0.05
    if rail or (clipped and vote < 0.45):
        return False, 0.0
    if (
        level == 6
        and n > 700
        and aspect > 1
        and 1.25 < reach < 2.3
        and occupancy > 0.64
        and border > 0.10
        and outline > 0.90
        and f[56] > 0.85
        and f[58] > 0.72
        and f[59] > 0.9
        and f[60] > 0.85
    ):
        # A low bar can be split by the depth threshold even when the
        # whole colour contour has continuous three-view support.
        return True, 0.58
    if eccentricity > 0.18 or border < 0.08 or striped > 0.30:
        return accepted, 0.0
    # The coarse grid can join the two faces of a tall, thin parcel to
    # the surrounding returns. Keep its narrow outline at the fine pitch
    # when the other scales still favor that proposal.
    if (
        level == 0
        and aspect > 1.10
        and reach < 0.25
        and vote > 0.74
        and occupancy > 0.70
        and outline > 0.86
    ):
        return accepted, 0.10
    if (
        level == 1
        and border > 0.20
        and fill > 0.68
        and n > 130
        and occupancy > 0.62
        and 0.65 < reach < 2.10
        and vote > 0.035
    ):
        # Two adjacent low parcels may share a single connected base.
        # Prefer separate compact silhouettes unless a dense upper
        # surface suggests the region is a fragment of a larger load.
        if (
            aspect < 0.65
            and f[19] < 0.65
            and (f[19] < 0.50 or score > 0.45)
            and outline > 0.85
            and score > 0.075
        ):
            return True, 0.30
        # A long central bar with a continuous top needs less texture.
        if aspect > 1.10 and upper > 0.55 and outline > 0.62:
            return True, 0.0
    if (
        level == 3
        and outline > 0.93
        and f[47] > 0.83
        and f[19] < 0.48
        and -0.75 < reach < 0.55
        and occupancy > 0.45
        and vote > 0.1
        and score > 0.30
    ):
        # A low front face and a taller back can share one complete
        # outline even when the depth mask fragments the raised area.
        return True, 0.62
    if outline > 0.70:
        # Keep a long second object or a narrow post when the other camera
        # views show a separate, well-populated silhouette.
        if (
            level in (0, 1)
            and n > 330
            and aspect > 1.0
            and reach < 2.1
            and occupancy > 0.45
            and vote > 0.09
        ):
            accepted = True
        if (
            level == 0
            and n > 100
            and occupancy > 0.62
            and reach < -0.48
            and score > 0.23
        ):
            accepted = True
    if (
        level == 3
        and (aspect > 0.70 or (aspect > 0.33 and reach < -0.75))
        and reach < 0.95
        and fill > 0.80
        and occupancy < 0.72
        and outline > 0.84
        and n > 450
        and score > 0.24
    ):
        # A long item with a gap in its returns splits into several upright
        # fragments on a fine grid. Prefer their common silhouette.
        return True, 0.43
    if (
        level == 6
        and f[56] > 0.75
        and f[59] > 0.78
        and outline > 0.85
        and reach > 0.5
        and fill > 0.86
    ):
        # A convex contour filled with depth samples can recover a thin
        # top, or separate a low parcel from the halo around its base.
        if reach > 0.75 and f[56] > 0.78:
            if (
                border > 0.20
                and n > 90
                and occupancy > 0.78
                and upper < 0.15
                and f[58] > 0.82
            ):
                return True, 0.27
            # A thin, level lid can occupy little of the image-aligned
            # rectangle even though it fills the oriented contour.
            if aspect > 0.95 and upper > 0.80 and vote > 0.68 and occupancy > 0.42:
                return accepted, 0.18
        if occupancy > 0.76:
            if vote > 0.09 and upper < 0.12:
                accepted = True
            if reach > 0.85 and upper < 0.60:
                return accepted, 0.27
    return accepted, 0.0


def find_candidates(
    scene: Scene,
    *,
    sample_count,
    cutoff,
    geometry,
    appearance,
    contour=None,
    contour_cutoff=None,
    contour_penalty=None,
    agreement=None,
):
    results = []
    pool = []
    proposals = []
    xyz = scene.cloud.xyz_mm
    if len(xyz) == 0:
        return []
    primary_mass = clipped_mass = 0
    best = 0.0
    weak = False
    resolved = False
    broad = []
    regions = _regions(scene, sample_count)
    if agreement is not None and len(agreement[0]) > 1:
        primary, isolated = _isolated(regions, geometry)
        if isolated is not None:
            return _complete(scene, isolated, sample_count)
        regions = chain(primary, regions)
    for level, rows, f in regions:
        if rows is None:
            accounted = primary_mass + clipped_mass
            if agreement is None:
                resolved = best > 0.85 and (
                    (not weak and primary_mass > 0.84 * f)
                    or (clipped_mass > 0.18 * f and accounted > 0.84 * f)
                )
                if resolved or (level >= 4 and best > 0.82 and accounted > 0.60 * f):
                    break
            else:
                # A clipped component can cover another parcel. Only stop
                # early when the boundary accounts for most of the support,
                # or a level, continuous lid accounts for the whole island.
                resolved = best > 0.85 and (
                    (clipped_mass > 0.76 * f and accounted > 0.84 * f)
                    or (not weak and primary_mass > 0.94 * f and best > 0.96)
                )
                if resolved:
                    break
            continue
        if level == -1:
            results.append(CandidateResult(Segment(rows), "eligible"))
            return results
        if f is None:
            clipped_mass += len(rows)
            results.append(CandidateResult(Segment(rows), "partially_visible"))
            continue
        score = _score(f, geometry)
        if 0.008 < score < 0.76 or f[17] > 0.23 or len(rows) < 210:
            views = _views(np.take(xyz, rows, axis=0), scene.views)
            f = np.concatenate((f, views))
            enhanced = _score(f, appearance)
            score = 0.2 * score + 0.8 * enhanced
            if (
                f[17] > 0.25
                and views[0] < 0.009
                and views[3] > 0.025
                and views[1] > 0.08
            ):
                # The support terminates along a stereo frame boundary.
                score = -1.0
            if views[11] >= 2 / 3 and score < 0.65:
                score = -1.0
        threshold = cutoff * (0.70 if not level else (1.45 if level >= 3 else 1))
        proposals.append((level, rows, f, score, threshold))
        if score < threshold:
            continue
        if not level:
            primary_mass += len(rows)
            if score < 0.82 or (
                agreement is not None and (f[5] < 0.88 or f[19] < 0.86)
            ):
                weak = True
        best = max(best, score)
        weak |= bool(level < 2 and f[1] > 0.59 and f[2] > 0.84)
    if contour is not None and not resolved:
        for rows, f in _outlined(scene, sample_count):
            score = _score(f, contour)
            if (f[17] > 0.30 and f[42] < 0.012) or f[53] >= 2 / 3:
                score = -1.0
            proposals.append((6, rows, f, score, contour_cutoff))
    votes = None
    if agreement is not None and not resolved and 0 < len(proposals) <= 48:
        models, weight, minimum, recover = agreement
        groups = []
        frames = None
        if len(models) > 1:
            normal = np.float32(scene.plane.normal)
            axes = _axes(normal)
            frames = []
        for lvl, rows, f, _, _ in proposals:
            if frames is not None:
                pts = xyz[rows]
                frames.append((pts @ axes.T, pts @ normal + scene.plane.offset_mm))
                if len(f) == 42:
                    f = np.concatenate((f, _views(pts, scene.views)))
            groups.append((lvl, rows, f))
        features = compare(groups, frames)
        votes = np.mean(
            [[_score(row, model) for row in features] for model in models], axis=0
        )
    for j, (level, rows, f, score, threshold) in enumerate(proposals):
        if score < 0:
            continue
        accepted = score >= threshold
        if votes is not None:
            vote = votes[j]
            accepted = (accepted or vote >= recover) and vote >= min(score, minimum)
            score += weight * (vote - score)
            if frames is not None:
                accepted, bonus = _silhouette_priority(
                    accepted, level, len(rows), score, vote, groups[j][2]
                )
                score += bonus
        if not accepted:
            if not level:
                results.append(CandidateResult(Segment(rows), "background"))
            continue
        if level < 2 and f[1] > 0.59 and f[2] > 0.84:
            broad.append(rows)
        priority = (
            score + 0.032 * (level == 0) + 0.04 * min(0, np.log(len(rows) / 1200))
        )
        if level in (2, 4) and len(rows) > 1600 and f[19] < 0.80 and f[5] > 0.84:
            priority -= 0.09
        if level == 5:
            priority -= 0.06
        if level == 6:
            priority -= contour_penalty
        if votes is not None:
            # When a contour is just one exposed flank of a larger
            # object, prefer comparable evidence covering both faces.
            size_prior = 0.025 * min(0.90, max(0.0, np.log(len(rows) / 800)))
            if level == 6:
                size_prior += 0.11 * min(1.3, max(-1.5, np.log(len(rows) / 1800)))
            priority += size_prior * (0.70 if frames is not None else 1.0)
            if level == 3 and f[2] < 0.55:
                priority += 0.04
            if level == 0 and f[5] > 0.78 and f[19] > 0.60:
                priority += 0.02
            # A dense vertical wall can hide a faint rear edge at fine
            # pitches. Trust a closed coarse footprint when the upper
            # surface also spans both sides of that footprint.
            if frames is not None and level in (1, 5):
                surface = features[j]
                if (
                    f[5] > 0.88
                    and f[19] > 0.66
                    and f[39] > 0.35
                    and min(surface[116:118]) > 0.91
                    and max(surface[111:113]) > 0.60
                ):
                    priority += 0.12
        pool.append((priority, rows, level))
    # Prefer a pair of well-supported roofs to one broad object only
    # when the two pieces account for most of its central surface.
    for rows in broad:
        for lev in (2, 4):
            pieces = [
                k
                for k, (p, r, lv) in enumerate(pool)
                if lv == lev
                and p > 0.30
                and 0.17 * len(rows) < len(r) < 0.70 * len(rows)
                and np.intersect1d(rows, r, assume_unique=True).size > 0.77 * len(r)
            ]
            if len(pieces) == 2 and sum(len(pool[k][1]) for k in pieces) > 0.51 * len(
                rows
            ):
                for k in pieces:
                    p, r, lv = pool[k]
                    pool[k] = (max(p, 1.08), r, lv)
                break
    pool = [(q, r) for q, r, _lv in pool]
    if agreement is not None and not pool and (proposals or clipped_mass):
        rows = reflective_strip(scene)
        if rows is not None:
            pool.append((1.0, rows))
    for rows in _select(pool, len(xyz)):
        results.append(CandidateResult(Segment(rows), "eligible"))
    if agreement is not None and len(agreement[0]) > 1:
        return _complete(scene, results, sample_count)
    return results


def _complete(scene, results, sample_count):
    """Recover a separate supporting surface below a tall object."""
    axes = None
    for i, candidate in enumerate(results):
        if candidate.decision != "eligible":
            continue
        if axes is None:
            axes = _axes(np.float32(scene.plane.normal))
        rows = candidate.segment.point_indices
        refined = expand(scene, rows, sample_count, axes)
        if refined is not rows:
            results[i] = CandidateResult(Segment(refined), "eligible")
    return results
