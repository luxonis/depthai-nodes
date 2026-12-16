"""Experimental v019 and guarded parent rules, with an independent Python color flood.

Thresholds and tests follow 214f8649980d85e61ada6721287c3d7270f3a46a. Only conclusive
unsplit parent views can avoid the v008 image solver.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import cv2
import numpy as np
from scipy import ndimage

from ..segmentation import Algorithm
from .growth import grow


def nearest_sites(region):
    return ndimage.distance_transform_edt(
        ~region, return_distances=False, return_indices=True
    )


def samples(image, nearest, query):
    return image[tuple(nearest[:, query])].astype(float)


def rgb_crop(view, box, scale):
    x, y, r, b = box
    crop = view.image[scale * y : scale * (b + 1), scale * x : scale * (r + 1)]
    image = cv2.resize(crop, (r - x + 1, b - y + 1), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image


def supported_margin(rgb, lab, inner, axis, contact, low, high, p):
    """Does the exposed strip match the seed across enough entire scanlines?"""
    if contact < 0 or contact >= inner.shape[axis] or low <= contact <= high:
        return False
    rows = slice(contact, low) if contact < low else slice(high + 1, contact + 1)
    seed = inner.astype(bool)
    lines = seed.any(axis=axis)
    samples = rgb[seed]
    band = rgb.swapaxes(0, axis)[rows][:, lines]
    matches = (band >= samples.min(axis=0)) & (band <= samples.max(axis=0))
    typical = np.median(lab[seed], axis=0)
    error = lab.swapaxes(0, axis)[rows][:, lines] - typical
    close = np.sum(error**2, axis=2) < p.image_contrast**2
    return bool(
        np.mean((matches.all(axis=2) & close).all(axis=0)) >= p.image_seed_fraction
    )


def local_cut(view, pixels, p):
    """One local iteration can request the original solver, never accept a box."""
    scale = p.grabcut_scale
    xy = np.floor(pixels[:, :2] / scale).astype(int)
    low, high = xy.min(axis=0), xy.max(axis=0)
    rim = max(1, math.ceil(p.image_margin_px / scale))
    pad = np.maximum(16, np.ceil((high - low) * p.grabcut_context).astype(int)) + rim
    x, y = scale * np.maximum(0, low - pad)
    right, bottom = scale * (high + pad + 1)
    patch = replace(view, image=view.image[y:bottom, x:right])
    solver = Algorithm(replace(p, grabcut_iterations=1))
    try:
        return bool(solver.image_complete(patch, pixels - (x, y, 0.0)))
    except cv2.error:
        return True


@dataclass(frozen=True)
class Patch:
    bounds: tuple
    crop: tuple
    observed: np.ndarray
    mask: np.ndarray
    contours: Sequence

    @classmethod
    def from_pixels(cls, pixels, scale, w, h):
        u, v = np.floor(pixels[:, :2] / scale).astype(int).T
        x_min, t, r, b = int(u.min()), int(v.min()), int(u.max()), int(v.max())
        x, y = max(0, x_min - 12), max(0, t - 12)
        end_x, end_y = min(w - 1, r + 12), min(h - 1, b + 12)
        observed = np.zeros((end_y - y + 1, end_x - x + 1), bool)
        observed[v - y, u - x] = True
        mask = cv2.morphologyEx(
            observed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
        return cls((x_min, t, r, b), (x, y, end_x, end_y), observed, mask, contours)

    def connected(
        self, view, p, lab, inner, count, leak, *, snapshot=False, margin_rgb=None
    ):
        """Retry artificial crop contacts in the complete v008 context."""
        scale = p.grabcut_scale
        h, w = (n // scale for n in view.image.shape[:2])
        x_min, t, r, b = self.bounds
        x, y, end_x, end_y = self.crop
        border = max(1, math.ceil(p.image_margin_px / scale))
        dx = max(16, math.ceil((r - x_min) * p.grabcut_context))
        dy = max(16, math.ceil((b - t) * p.grabcut_context))
        left, top = max(border - 1, x_min - dx + 1), max(border - 1, t - dy + 1)
        right, bottom = min(w - border, r + dx - 1), min(h - border, b + dy - 1)
        if not (left < x_min <= r < right and top < t <= b < bottom):
            return False
        full = left, top, right, bottom
        small = max(left, x), max(top, y), min(right, end_x), min(bottom, end_y)
        touches = any(a == b_ for a, b_ in zip(small, full, strict=True))
        boxes = [small, full] if small != full and (not leak or touches) else [full]
        source = np.s_[t - y : b - y + 1, x_min - x : r - x + 1]
        for box in boxes:
            x0, y0, x1, y1 = box
            seed = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            footprint = np.s_[t - y0 : b - y0 + 1, x_min - x0 : r - x0 + 1]
            seed[footprint] = inner[source]
            colors = (
                lab[y0 - y : y1 - y + 1, x0 - x : x1 - x + 1]
                if box == small
                else cv2.cvtColor(rgb_crop(view, box, scale), cv2.COLOR_RGB2LAB)
            )
            result = grow(colors, seed, p.image_contrast, leak=leak, snapshot=snapshot)
            if result is None:
                if leak:
                    return False
                continue
            if leak:
                row, col = result
                col, row = x0 + col, y0 + row
                if col not in (left, right) and row not in (top, bottom):
                    continue
                if margin_rgb is None:
                    return True
                vertical = row in (border - 1, h - border) and supported_margin(
                    margin_rgb, lab, inner, 0, row - y, t - y, b - y, p
                )
                horizontal = col in (border - 1, w - border) and supported_margin(
                    margin_rgb, lab, inner, 1, col - x, x_min - x, r - x, p
                )
                return vertical or horizontal
            if (
                np.count_nonzero(
                    cast(np.ndarray, result)[footprint] & self.observed[source]
                )
                / count
                < p.image_seed_fraction
            ):
                return False
            support = cv2.dilate(self.mask, np.ones((3, 3), np.uint8))[
                t - y - 1 : b - y + 2, x_min - x - 1 : r - x + 2
            ]
            nearby = cast(np.ndarray, result)[
                t - y0 - 1 : b - y0 + 2, x_min - x0 - 1 : r - x0 + 2
            ]
            return (
                np.count_nonzero(nearby & support) / np.count_nonzero(result)
                >= p.image_explanation_fraction
            )
        return False


@dataclass(frozen=True)
class Boundary:
    support_fraction: float
    maximum_support_gap_mm: float
    minimum_floating_gap_mm: float
    clear_margin_cells: int
    narrow_margin_cells: int
    minimum_area_cells: int
    small_area_cells: int
    minimum_solidity: float
    minimum_observed: float
    minimum_extent: float
    weak_contrast_fraction: float
    outer_contrast_fraction: float
    require_closed_support: bool
    verify_leakage: bool
    verify_ambiguous_views: bool
    fragment_guards: bool = False

    def recheck(self, view, pixels, p, occluded):
        """For an isolated interior veto, ask whether full GrabCut is required."""
        if not self.fragment_guards:
            return False
        margin = self.narrow_margin_cells * p.grabcut_scale
        upper = np.asarray(view.image.shape[1::-1]) - margin
        if np.any(pixels[:, :2] < margin) or np.any(pixels[:, :2] >= upper):
            return False
        return not occluded or local_cut(view, pixels, p)

    def __post_init__(self):
        if type(self.fragment_guards) not in (bool,):
            raise ValueError("Invalid fragment policy")
        if not all(
            flag is True
            for flag in (
                self.require_closed_support,
                self.verify_leakage,
                self.verify_ambiguous_views,
            )
        ):
            raise ValueError("Only the complete v019 checks are supported")
        for value in (
            self.support_fraction,
            self.minimum_solidity,
            self.minimum_observed,
            self.minimum_extent,
            self.weak_contrast_fraction,
            self.outer_contrast_fraction,
        ):
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("Invalid fraction")
        for value in (
            self.clear_margin_cells,
            self.narrow_margin_cells,
            self.minimum_area_cells,
            self.small_area_cells,
        ):
            if type(value) not in (int,) or value <= 0:
                raise ValueError("Invalid cell count")
        for value in (self.maximum_support_gap_mm, self.minimum_floating_gap_mm):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Invalid height gap")
        if (
            self.maximum_support_gap_mm >= self.minimum_floating_gap_mm
            or self.narrow_margin_cells >= self.clear_margin_cells
            or self.small_area_cells >= self.minimum_area_cells
        ):
            raise ValueError("Overlapping conditions")

    def decide(self, view, pixels, heights, p):
        """Return True for support, False for a possible veto, None to defer."""
        near = np.count_nonzero(heights <= p.elevation_mm + self.maximum_support_gap_mm)
        support = view.role == "color" and near >= self.support_fraction * len(pixels)
        floating = heights.min() > p.elevation_mm + self.minimum_floating_gap_mm
        scale = p.grabcut_scale
        h, w = view.image.shape[:2]
        if not (support or floating) or h % scale or w % scale:
            return None
        h, w = h // scale, w // scale
        patch = Patch.from_pixels(pixels, scale, w, h)
        x_min, t, r, b = patch.bounds
        frame = min(x_min, t, w - 1 - r, h - 1 - b)
        observed = int(patch.observed.sum())
        if (
            floating
            and frame >= self.narrow_margin_cells
            and observed >= self.small_area_cells
        ):
            return None
        mask = patch.mask
        if support:
            if frame < self.clear_margin_cells or observed < self.minimum_area_cells:
                return None
            area = cv2.countNonZero(mask)
            hull = cv2.convexHull(np.vstack(patch.contours))
            width, length = cv2.minAreaRect(hull)[1]
            if (
                observed < self.minimum_observed * area
                or max(map(cv2.contourArea, patch.contours))
                < self.minimum_solidity * cv2.contourArea(hull)
                or area < self.minimum_extent * (width + 1) * (length + 1)
            ):
                return None
        rgb = rgb_crop(view, patch.crop, scale)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
        border = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > mask
        if cv2.countNonZero(inner) < 5 or not border.any():
            return None
        inside = nearest_sites(inner > 0)
        interior = samples(lab, inside, border)
        for size in (5, 9):
            exterior = cv2.dilate(mask, np.ones((size, size), np.uint8)) == 0
            if not exterior.any():
                return None
            outside = nearest_sites(exterior)
            delta = samples(lab, outside, border) - interior
            strong = np.mean(np.sum(delta * delta, axis=1) >= p.image_contrast**2)
            if support and (
                strong < p.contrast_fraction
                or (size == 9 and strong < self.outer_contrast_fraction)
            ):
                return None
            if floating and strong >= self.weak_contrast_fraction:
                return None
        if support:
            if view.image.ndim != 3 or view.image.shape[2] != 3:
                return None
            fringe = patch.observed & (inner == 0)
            if fringe.any():
                diff_in = lab[fringe] - samples(lab, inside, fringe)
                diff_out = lab[fringe] - samples(lab, outside, fringe)
                lost = np.count_nonzero(
                    (diff_in**2).sum(axis=1) >= (diff_out**2).sum(axis=1)
                )
                if (observed - lost) / observed < p.image_seed_fraction:
                    return None
        margin_test = (
            self.fragment_guards and floating and frame < self.narrow_margin_cells
        )
        if patch.connected(
            view,
            p,
            lab,
            inner,
            observed,
            leak=bool(floating),
            snapshot=self.fragment_guards,
            margin_rgb=rgb if margin_test else None,
        ):
            return bool(support)
        return None
