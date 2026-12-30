"""Optional contour proposals for incomplete or ambiguous support islands."""

import math

import cv2
import numpy as np

from ..callbacks import project_points


def _block(before, after):
    """Repeated overlaps of unit input pixels with target pixel intervals."""

    common = math.gcd(before, after)
    width = before // common
    count = after // common
    if width > 33 or count > 12 or width % 2 == 0 or count < 2 or width < 2 * count:
        return None
    src = np.arange(width) * count
    dst = np.arange(count)[:, None] * width
    common_area = np.minimum(src + count, dst + width) - np.maximum(src, dst)
    return np.float32(np.maximum(0, common_area) / width)


def _area_resize(image, size):
    """Downsample a color image by the exact fractional area of each pixel.

    For small rational ratios, all intervals repeat in short blocks. Apply
    the same two separable weight matrices to each block. Odd source block
    lengths avoid half-integer ties when rounding the two-dimensional sum.
    Integer scales and uncommon ratios use the general OpenCV path.
    """

    h, w = image.shape[:2]
    x, y = size
    if h == y and w == x:
        return image
    vertical = _block(h, y)
    horizontal = _block(w, x)
    if vertical is None or horizontal is None or image.ndim != 3:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    c = image.shape[2]
    # Bound temporary storage to a handful of scan lines.
    step = vertical.shape[1] * 6
    height = vertical.shape[0] * 6
    result = np.empty((y, x, c), np.uint8)
    for row in range(0, h, step):
        source = image[row : row + step].reshape(-1, vertical.shape[1], w * c)
        reduced = vertical @ source
        packed = reduced.reshape(-1, w, c).transpose(0, 2, 1).copy()
        final = packed.reshape(-1, horizontal.shape[1]) @ horizontal.T
        start = row // step * height
        result[start : start + height] = (
            np.rint(final).reshape(-1, c, x).transpose(0, 2, 1)
        )
    return result


def _contours(image):
    """Find solid, unclipped outlines and suppress duplicate enclosed edges."""
    scale = min(1.0, 720 / image.shape[1])
    sz = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    img = _area_resize(image, sz)
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (3, 3), 0.65)
    edges = cv2.Canny(blur, 24, 55)
    seen = []
    for rad in (3, 7):
        grid = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad)),
        )
        cnts = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        opts = []
        for c in cnts:
            ar = cv2.contourArea(c)
            if ar < 0.0008 * h * w or ar > 0.63 * h * w:
                continue
            x, y, a, b = cv2.boundingRect(c)
            if min(x, y, w - x - a, h - y - b) < 0.022 * min(w, h):
                continue
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            if ar < 0.55 * area:
                continue
            _, dims, _ = cv2.minAreaRect(hull)
            ratio = min(dims) / max(dims)
            if min(dims) < 5 or area < 0.54 * np.prod(dims):
                continue
            opts.append((area, hull, ar, ratio, (x, y, a, b), dims))
        for area, hull, ar, ratio, bounds, dims in sorted(opts, key=lambda x: -x[0])[
            :16
        ]:
            x, y, a, b = bounds
            xy = np.array([x, y, x + a, y + b])
            if any(np.max(abs(z - xy)) < max(a, b) * 0.045 for z in seen):
                continue
            seen.append(xy)
            if len(seen) > 14:
                return
            yield (
                hull,
                scale,
                (x, y, a, b),
                np.array([area / (h * w), ar / area, ratio, area / np.prod(dims)]),
            )


def outlines(scene, sample_count):
    """Select elevated rows inside an outline with consistent image occupancy."""
    pl = scene.plane
    xyz = scene.cloud.xyz_mm
    stride = len(xyz) // sample_count | 1
    z = xyz[::stride] @ np.float32(pl.normal) + pl.offset_mm
    if (z > 2).sum() < 12:
        return
    view = next(v for v in scene.views if v.role == "color")
    pix = None
    for hull, scale, (x, y, a, b), info in _contours(view.image):
        if pix is None:
            rows = np.flatnonzero(z > 2.0).astype(np.int32)
            pts = xyz[rows * stride]
            proj = project_points(pts, view)
            pix = np.int32(np.nan_to_num(proj[:, :2] * scale, nan=-2) + 0.5)
            depth = np.float32(proj[:, 2])
            u, v = pix.T.copy()
        ok = (u >= x) & (u < x + a) & (v >= y) & (v < y + b)
        ix = np.flatnonzero(ok)
        if len(ix) < 12:
            continue
        tile = np.zeros((b, a), np.uint8)
        cv2.fillConvexPoly(tile, hull - (x, y), 1)
        ix = ix[tile[v[ix] - y, u[ix] - x] > 0]
        if len(ix) < 12:
            continue
        raw = rows[ix]
        d = depth[ix]
        h = z[raw]
        valid = h < 0.8 * d
        if valid.sum() < 12:
            continue
        hi = np.quantile(h[valid], 0.90)
        threshold = min(0.30 * hi, 0.025 * np.mean(d))
        keep = valid & (h > max(3.0, threshold))
        if keep.sum() < 12:
            continue
        k = ix[keep]
        q = pix[k]
        area = cv2.contourArea(cv2.convexHull(q))
        cov = area / max(1, cv2.contourArea(hull))
        if cov < 0.45:
            continue
        yield (
            rows[k] * stride,
            np.r_[info, cov, len(k) / len(ix), len(k) / (len(z) * info[0])],
        )


def _highlights(view):
    scale = 640 / view.image.shape[1]
    img = _area_resize(view.image, (640, round(scale * view.image.shape[0])))
    if img.ndim > 2:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(img)[0]
    if raw is None:
        return
    lines = raw.reshape(-1, 2, 2)
    L = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    active = (
        (L > 64)
        & (L < 0.58 * 640)
        & (lines > 24).all((1, 2))
        & (lines < np.array(img.shape[::-1]) - 24).all((1, 2))
    )
    order = np.flatnonzero(active)
    for k in order[np.argsort(-L[active])][:20]:
        row = lines[k]
        axis = (row[1] - row[0]) / L[k]
        mid = row.mean(0)
        across = np.array([-axis[1], axis[0]])
        vec = lines[order] - mid
        u = vec @ axis
        v = vec @ across
        j = np.flatnonzero(
            (u[:, 0] > 0.37 * L[k])
            & (u[:, 1] < -0.37 * L[k])
            & (abs(v[:, 0] - v[:, 1]) < 0.025 * L[k])
            & (np.max(abs(v), 1) < 0.05 * L[k])
            & (abs(v.mean(1)) > 1.3)
            & (L[order] <= L[k])
        )
        if len(j):
            yield mid + 0.5 * v[j[0]].mean() * across, axis, across, L[k]


def _rail_side(view, mid, axis, across, length):
    # Estimate which side of an edge contains two matching, short returns.
    t = np.linspace(-0.60, 0.60, 97)
    offset = np.array([0.032, 0.046, 0.060, 0.074])
    delta = np.r_[-offset, offset]
    xy = mid + length * (t[None, :, None] * axis + delta[:, None, None] * across)
    pix = xy * (view.image.shape[1] / 640)
    patch = cv2.remap(view.image, np.float32(pix), None, cv2.INTER_LINEAR)
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    patch = patch.astype(np.float32)
    peak = patch.reshape(2, 4, 97).mean(axis=1)

    def score(p):
        # The two ends must be bright or dark together, with strong
        # contrast to the local background on either side.
        base = 0.5 * (p[:, 29:68].mean(1) + p[:, [0, 1, 2, -3, -2, -1]].mean(1))
        corr = np.minimum(p[:, 4:13].max(1), p[:, -13:-4].max(1)) - base
        return corr

    conf = np.maximum(score(peak), score(-peak))
    delta = conf[1] - conf[0]
    return np.sign(delta) if conf.max() > 32 and abs(delta) > 18 else 0


def reflective_strip(scene):
    """Use a specular stripe only when stereo and elevated support agree."""
    color = next(v for v in scene.views if v.role == "color")
    if len(scene.views) < 3:
        return None
    raw = list(_highlights(color))
    if not raw:
        return
    stereo = [v for v in scene.views if v.role != "color"]
    opts = [list(_highlights(v)) for v in stereo]
    if not any(opts):
        return
    xyz = scene.cloud.xyz_mm
    pl = scene.plane
    z = xyz @ np.float32(pl.normal) + pl.offset_mm
    pos = np.flatnonzero(z > 2.0).astype(np.int32)
    if len(pos) < 30:
        return
    uv = project_points(xyz[pos], color)[:, :2] * (640 / color.image.shape[1])
    for mid, axis, across, length in raw:
        if (
            np.max(
                abs(
                    mid
                    / np.array(color.image.shape[1::-1])
                    * color.image.shape[1]
                    / 640
                    - 0.5
                )
            )
            > 0.34
        ):
            continue
        delta = uv - mid
        ix = np.flatnonzero(
            (abs(delta @ axis) < 0.516 * length) & (abs(delta @ across) < 0.18 * length)
        )
        if len(ix) < 32:
            continue
        local = pos[ix]
        camera = np.array(color.scene_to_camera_mm)
        d = np.median(xyz[local] @ camera[2, :3] + camera[2, 3])
        extent = length * d / (color.intrinsics[0][0] * 640 / color.image.shape[1])
        valid = z[local] < 0.24 * extent
        if valid.sum() < 32:
            continue
        diff = delta[ix] @ across
        # The highlight lies at the boundary of the visible side. Find
        # a contiguous band whose returns span most of the major axis.
        side = _rail_side(color, mid, axis, across, length)
        for sign in [side] if side else [1, -1]:
            keep = (
                valid & (sign * diff > -0.015 * length) & (sign * diff < 0.14 * length)
            )
            if keep.sum() < 32:
                continue
            u = delta[ix[keep]] @ axis / length
            if (
                np.ptp(u) < 0.79
                or np.count_nonzero(np.bincount(np.int32((u + 0.52) * 10))) < 7
            ):
                continue
            if np.ptp(diff[keep]) < 0.079 * length:
                continue
            selected = local[keep]
            if np.quantile(z[selected], 0.90) < (0.022 if side else 0.05) * extent:
                continue
            hits = 0
            samples = xyz[selected[:: max(1, len(selected) // 128)]]
            for view, edges in zip(stereo, opts):
                pix = project_points(samples, view)[:, :2] * (640 / view.image.shape[1])
                for center, _, cross, dim in edges:
                    if (
                        np.linalg.norm(np.mean(pix, axis=0) - center) < 0.25 * dim
                        and abs(cross @ axis) < 0.13
                        and 0.55 * length < dim < 1.6 * length
                    ):
                        hits += 1
                        break
            if hits == len(opts):
                return selected
