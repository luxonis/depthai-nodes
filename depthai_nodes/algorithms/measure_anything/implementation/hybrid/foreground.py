"""Original v008 GrabCut with inexpensive rejection before contrast scoring."""

from functools import cached_property
from typing import Any, cast

import cv2
import numpy as np
from scipy import ndimage


class ImageLayer:
    """Lazy read-only intermediates shared only within one calibrated scene."""

    def __init__(self, view, scale):
        self.view = view
        h, w = view.image.shape[:2]
        self.shape = (max(1, h // scale), max(1, w // scale))

    @cached_property
    def rgb(self):
        image = cv2.resize(
            self.view.image, self.shape[::-1], interpolation=cv2.INTER_AREA
        )
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image.flags.writeable = False
        return image

    @cached_property
    def uniform(self):
        image = self.rgb
        return np.array_equal(image[0, 0], image[-1, -1]) and np.all(
            image == image[0, 0]
        )

    @cached_property
    def lab(self):
        image = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB)
        image.flags.writeable = False
        return image

    def lab_region(self, crop):
        return self.lab[crop]


def touches_edge(fg, lo, hi, border):
    """Preserve both the image margin and all four three-pixel ROI bands."""
    if (
        fg[:border].any()
        or fg[-border:].any()
        or fg[:, :border].any()
        or fg[:, -border:].any()
    ):
        return True
    for axis, lower, upper in ((fg, lo[1], hi[1]), (fg.T, lo[0], hi[0])):
        if lower > 0 and axis[lower - 1 : lower + 2].any():
            return True
        if upper < len(axis) - 1 and axis[upper - 1 : upper + 2].any():
            return True
    return False


def contrast_window(binary):
    """Retain all inner sites and the complete two-cell dilation plus one.

    Boundary queries are at most one cell beyond the foreground box. Any exterior site
    outside this window has a strictly closer exterior site at its projection onto the
    window edge. Keep all possible ties.
    """
    x, y, w, h = cv2.boundingRect(binary)
    return np.s_[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]


def contrast(image, fg, p, layer=None):
    """Only boundary pixels enter the mean."""
    square = np.ones((5, 5), np.uint8)
    binary = fg.astype(np.uint8)
    crop = contrast_window(binary)
    binary = binary[crop]
    inner = cv2.erode(binary, square).astype(bool)
    outer = ~cv2.dilate(binary, square).astype(bool)
    boundary = cv2.dilate(binary, np.ones((3, 3), np.uint8)).astype(bool) & ~fg[crop]
    if not inner.any() or not outer.any() or not boundary.any():
        return False

    lab = (
        layer.lab_region(crop)
        if layer is not None
        else cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[crop]
    )

    def neighbors(region):
        nearest = ndimage.distance_transform_edt(
            ~region, return_distances=False, return_indices=True
        )
        return lab[tuple(cast(np.ndarray, nearest)[:, boundary])].astype(float)

    delta = np.linalg.norm(neighbors(inner) - neighbors(outer), axis=1)
    return np.mean(delta >= p.image_contrast) >= p.contrast_fraction


def foreground(view, pixels, p, layer=None):
    """Return a boolean mask on success, False otherwise, as in segmentation."""
    scale = p.grabcut_scale
    h, w = view.image.shape[:2]
    if layer is None:
        layer = ImageLayer(view, scale)
    image, shape = layer.rgb, layer.shape
    if p.image_contrast > 0 and p.contrast_fraction > 0 and layer.uniform:
        return False

    coords = np.floor(pixels[:, :2] / [w / shape[1], h / shape[0]]).astype(int)
    coords = np.clip(coords, [0, 0], np.array(shape[::-1]) - 1)
    seeds = np.zeros(shape, np.uint8)
    seeds[coords[:, 1], coords[:, 0]] = 1
    square = np.ones((3, 3), np.uint8)
    seeds = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, square)
    contours, _ = cv2.findContours(seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(seeds, contours, -1, 1, cv2.FILLED)
    low, high = coords.min(axis=0), coords.max(axis=0)
    margin = np.maximum(np.ceil((high - low) * p.grabcut_context).astype(int), 16)
    lo = np.maximum(low - margin, 0)
    hi = np.minimum(high + margin, np.array(shape[::-1]) - 1)
    mask = np.full(shape, cv2.GC_BGD, np.uint8)
    mask[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1] = cv2.GC_PR_BGD
    mask[seeds > 0] = cv2.GC_PR_FGD
    sure = cv2.erode(seeds, np.ones((5, 5), np.uint8)) > 0
    if np.count_nonzero(sure) < 5:
        return False
    mask[sure] = cv2.GC_FGD
    if not np.any(mask == cv2.GC_BGD):
        distance = cast(np.ndarray, ndimage.distance_transform_edt(~seeds.astype(bool)))
        mask[distance > max(5, float(distance.max()) * 0.9)] = cv2.GC_BGD
        if not np.any(mask == cv2.GC_BGD):
            return False

    cv2.setRNGSeed(0)
    cv2.grabCut(
        image,
        mask,
        cast(Any, None),
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        p.grabcut_iterations,
        cv2.GC_INIT_WITH_MASK,
    )
    binary = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary, cast(Any, 8))
    keep = np.zeros(count, bool)
    keep[labels[sure]] = True
    keep[0] = False
    fg = keep[labels]
    if touches_edge(fg, lo, hi, max(1, int(np.ceil(p.image_margin_px / scale)))):
        return False
    if p.image_seed_fraction:
        # Distinct observed cells, excluding the morphologically filled holes.
        cells = np.unique(coords[:, 1] * shape[1] + coords[:, 0])
        if np.mean(fg.ravel()[cells]) < p.image_seed_fraction:
            return False
    if p.image_explanation_fraction:
        explained = cv2.dilate(seeds, square).astype(bool)
        area = np.count_nonzero(fg)
        if (
            not area
            or np.count_nonzero(fg & explained) / area < p.image_explanation_fraction
        ):
            return False
    if p.image_contrast > 0 and not contrast(image, fg, p, layer):
        return False
    return fg
