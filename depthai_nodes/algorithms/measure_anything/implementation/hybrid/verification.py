"""Image and depth support for the single-worker Python verifier.

This policy is opt-in. The original geometry and legacy foreground path remain separate.
Image padding makes every new grid boundary an integer pixel, so the existing guarded
integer projections stay valid even on odd image dimensions.
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from typing import Any, cast

import cv2
import numpy as np
from scipy import ndimage

from .boundary import Boundary
from .foreground import contrast


@dataclass(frozen=True)
class Retry:
    minimum_cohesion: float
    minimum_edge_support: float


@dataclass(frozen=True)
class Policy:
    context: float
    bins: int
    sigma: float
    edge_low: int
    edge_high: int
    edge_close: int
    weak_contrast_retry: Retry | None

    @classmethod
    def parse(cls, specification):
        """Require complete settings, including an explicit retry choice."""
        if not isinstance(specification, dict) or set(specification) != set(
            cls.__annotations__
        ):
            raise ValueError("Expected complete foreground verification settings")
        values = specification.copy()
        retry = values.pop("weak_contrast_retry")
        if retry is not None:
            if (
                not isinstance(retry, dict)
                or set(retry) != set(Retry.__annotations__)
                or any(
                    type(v) not in (int, float) or not 0 <= v <= 1
                    for v in retry.values()
                )
            ):
                raise ValueError("Invalid weak-contrast retry thresholds")
            retry = Retry(**retry)
        policy = cls(**values, weak_contrast_retry=retry)
        if (
            type(policy.context) not in (int, float)
            or not math.isfinite(policy.context)
            or policy.context < 0
        ):
            raise ValueError("Expected a finite nonnegative image context")
        if (
            type(policy.bins) not in (int,)
            or not 2 <= policy.bins <= 64
            or type(policy.sigma) not in (int, float)
            or not 0 < policy.sigma <= 4
        ):
            raise ValueError("Invalid appearance histogram settings")
        if (
            type(policy.edge_low) not in (int,)
            or type(policy.edge_high) not in (int,)
            or not 0 <= policy.edge_low < policy.edge_high
            or type(policy.edge_close) not in (int,)
            or policy.edge_close not in (0, 1, 3, 5, 7)
        ):
            raise ValueError("Invalid image edge settings")
        return policy


def in_frame(view, pixels, margin):
    x, y, z = pixels.T
    h, w = view.image.shape[:2]
    return (
        np.isfinite(pixels).all()
        and z.min() > 0
        and x.min() >= margin
        and y.min() >= margin
        and x.max() < w - margin
        and y.max() < h - margin
    )


def grid_coordinates(pixels, scale):
    u = (pixels[:, 0] / scale).astype(np.intp)
    v = (pixels[:, 1] / scale).astype(np.intp)
    return u, v, u.min(), u.max(), v.min(), v.max()


class FramedSites:
    """Check image limits once and share coordinates within a single view check."""

    def __init__(self, view, pixels, scale, margin):
        self.view, self.pixels, self.scale, self.margin = view, pixels, scale, margin
        self.grid = None
        if in_frame(view, pixels, margin):
            self.grid = grid_coordinates(pixels, scale)
            self.grid[0].flags.writeable = self.grid[1].flags.writeable = False

    def coordinates(self, view, pixels, scale, margin):
        if (
            self.grid is None
            or view is not self.view
            or pixels is not self.pixels
            or scale != self.scale
            or margin > self.margin
        ):
            raise ValueError(
                "Shared grid requires the same framed projection and scale"
            )
        return self.grid


@dataclass(frozen=True)
class Evidence:
    mask: np.ndarray | None
    reason: str
    branch: str | None = None
    fallback: bool = False

    @property
    def positive(self):
        return self.mask is not None


class Raster:
    """One read-only view at an exact integer pixel scale; no inter-frame cache."""

    def __init__(self, view, scale):
        self.view, self.scale = view, scale
        h, w = view.image.shape[:2]
        self.shape = ((h + scale - 1) // scale, (w + scale - 1) // scale)

    def _resize(self, region):
        """Keep area bins aligned to the physical origin, including partial end
        cells."""
        y, x = region
        scale = self.scale
        h, w = y.stop - y.start, x.stop - x.start
        image = self.view.image[
            y.start * scale : y.stop * scale, x.start * scale : x.stop * scale
        ]
        bottom, right = h * scale - image.shape[0], w * scale - image.shape[1]
        if bottom or right:
            image = cv2.copyMakeBorder(image, 0, bottom, 0, right, cv2.BORDER_REPLICATE)
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image.flags.writeable = False
        return image

    def _small(self, region):
        y, x = region
        return (y.stop - y.start) * (x.stop - x.start) * 2 < self.shape[0] * self.shape[
            1
        ]

    @cached_property
    def rgb(self):
        return self._resize(np.s_[0 : self.shape[0], 0 : self.shape[1]])

    def rgb_region(self, region):
        if "rgb" in vars(self) or not self._small(region):
            return self.rgb[region]
        return self._resize(region)

    @cached_property
    def lab(self):
        image = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB)
        image.flags.writeable = False
        return image

    def lab_region(self, region):
        # The contrast window may extend up to three cells beyond the view.
        y, x = region
        region = np.s_[
            y.start : min(y.stop, self.shape[0]), x.start : min(x.stop, self.shape[1])
        ]
        if "lab" in vars(self) or not self._small(region):
            return self.lab[region]
        image = cv2.cvtColor(self.rgb_region(region), cv2.COLOR_RGB2LAB)
        image.flags.writeable = False
        return image

    @staticmethod
    def _uniform(rgb):
        return np.array_equal(rgb[0, 0], rgb[-1, -1]) and np.all(rgb == rgb[0, 0])

    @cached_property
    def uniform(self):
        return self._uniform(self.rgb)

    def _quantize(self, rgb, bins):
        if self.view.image.ndim == 2:
            indices = rgb[..., 0].astype(np.int32) * bins // 256
        else:
            quantized = rgb.astype(np.int32) * bins // 256
            indices = (quantized[..., 0] * bins + quantized[..., 1]) * bins + quantized[
                ..., 2
            ]
        indices.flags.writeable = False
        return indices

    def histogram_indices(self, bins):
        if not hasattr(self, "_histograms"):
            self._histograms = {}
        if bins not in self._histograms:
            self._histograms[bins] = self._quantize(self.rgb, bins)
        return self._histograms[bins]

    def appearance_indices(self, region, bins):
        """A uniform patch alone cannot prove that the entire view is uniform."""
        if "rgb" not in vars(self) and self._small(region):
            rgb = self._resize(region)
            if not self._uniform(rgb):
                return self._quantize(rgb, bins)
        return None if self.uniform else self.histogram_indices(bins)[region]

    def edge_maps(self, low, high, closing):
        if not hasattr(self, "_edge_maps"):
            self._edge_maps = {}
        key = low, high, closing
        if key not in self._edge_maps:
            gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, low, high, L2gradient=True)
            barrier = (
                cv2.morphologyEx(
                    edges, cv2.MORPH_CLOSE, np.ones((closing, closing), np.uint8)
                )
                if closing
                else edges
            )
            edges.flags.writeable = barrier.flags.writeable = False
            self._edge_maps[key] = edges, barrier
        return self._edge_maps[key]


@lru_cache(maxsize=1)
def _smoothing(bins, sigma):
    """Gaussian weights with the nearest-edge extension on each axis.

    Each pair of grey bins uses the same coefficient in three directions. Only filter
    coefficients persist between scenes.
    """
    weights = ndimage.gaussian_filter1d(np.eye(bins), sigma, axis=0, mode="nearest")
    rgb, gray = weights.astype(np.float32), weights**3
    rgb.flags.writeable = gray.flags.writeable = False
    return rgb, gray


def _smooth_rgb(delta, kernel):
    """Apply one small separable filter along red, green, then blue."""
    bins = len(kernel)
    red = (kernel @ delta.reshape(bins, -1)).reshape((bins,) * 3)
    return (kernel @ red) @ kernel.T


def _histogram_mask(indices, gray, local_seed, policy):
    bins = policy.bins

    def distribution(values):
        counts = np.bincount(values, minlength=bins if gray else bins**3)
        return counts.astype(np.float64 if gray else np.float32) / len(values)

    # Gaussian filtering is linear. Smooth the signed class difference
    # once, and assign ties to background.
    delta = distribution(indices[local_seed]) - distribution(indices[~local_seed])
    rgb_kernel, gray_kernel = _smoothing(bins, policy.sigma)
    scores = gray_kernel @ delta if gray else _smooth_rgb(delta, rgb_kernel)
    return scores.ravel()[indices] > 0


class Verifier:
    """Lazy image computation shared only by the parents of one Scene."""

    def __init__(self, policy, parameters, boundary=None):
        self.policy, self.p, self.boundary = policy, parameters, boundary
        self.rasters = {}

    def _half_cut(self, seeds, raw, roi, layer):
        """Propose a coarse local mask, then retest at the original grid pitch."""
        h, w = seeds.shape
        size = ((w + 1) // 2, (h + 1) // 2)
        coarse = cv2.resize(seeds, size, interpolation=cv2.INTER_AREA)
        inner = cv2.erode(coarse, np.ones((3, 3), np.uint8)) > 0
        outer = cv2.dilate(coarse, np.ones((11, 11), np.uint8)) == 0
        if np.count_nonzero(inner) < 5 or np.count_nonzero(outer) < 5:
            return Evidence(None, "insufficient_seed")

        labels = np.where(coarse, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        labels[inner], labels[outer] = cv2.GC_FGD, cv2.GC_BGD
        image = cv2.resize(layer.rgb[roi], size, interpolation=cv2.INTER_AREA)
        cv2.setRNGSeed(0)
        cv2.grabCut(
            image,
            labels,
            cast(Any, None),
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            1,
            cv2.GC_INIT_WITH_MASK,
        )
        # Preserve the actual ROI extent on odd dimensions. The enlarged
        # labels cannot establish coverage or clearance by themselves.
        proposal = cv2.resize(labels & 1, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        sure = cv2.erode(seeds, np.ones((5, 5), np.uint8)).view(bool)
        mask = self._connected(proposal.view(bool), sure, 8)
        return self._finish(mask, seeds, raw, roi, layer)

    @staticmethod
    def _expand(local, roi, layer):
        mask = np.zeros(layer.shape, bool)
        mask[roi] = local
        mask.flags.writeable = False
        return mask

    def _inside_frame(self, bounds, x0, y0, layer):
        x, y, width, height = bounds
        h, w = layer.view.image.shape[:2]
        scale, margin = layer.scale, self.p.image_margin_px
        return (
            width > 0
            and height > 0
            and min(x0 + x, y0 + y) * scale >= margin
            and (x0 + x + width) * scale <= w - margin
            and (y0 + y + height) * scale <= h - margin
        )

    def segment(
        self, view, pixels, *, mask_required=False, retry_supported=None, sites=None
    ):
        policy, p = self.policy, self.p
        if pixels.ndim != 2 or not len(pixels) or pixels.shape[1] != 3:
            return Evidence(None, "invalid_projection")
        if sites is None and not in_frame(view, pixels, 0):
            return Evidence(None, "invalid_projection")
        scale = p.visibility_grid_px
        key = view.role, scale
        if key not in self.rasters:
            self.rasters[key] = Raster(view, scale)
        layer = self.rasters[key]
        # Integer coordinates after the frame guard. Work on one local grid,
        # keeping the unfilled observations separate from the interior seed.
        u, v, left, right, top, bottom = (
            grid_coordinates(pixels, scale)
            if sites is None
            else sites.coordinates(view, pixels, scale, 0)
        )
        dx = max(16, math.ceil((right - left) * policy.context))
        dy = max(16, math.ceil((bottom - top) * policy.context))
        x0, x1 = max(0, left - dx), min(layer.shape[1], right + dx + 1)
        y0, y1 = max(0, top - dy), min(layer.shape[0], bottom + dy + 1)
        roi = np.s_[y0:y1, x0:x1]
        raw = np.zeros((y1 - y0, x1 - x0), np.uint8)
        raw.ravel()[(v - y0) * raw.shape[1] + u - x0] = 1
        seeds = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # A parent outline cannot supply a partition mask.
        support = None if mask_required else retry_supported
        evidence = self._appearance(seeds, raw, roi, layer, support)
        if evidence.branch is None:
            evidence = replace(evidence, branch="histogram")
        if (
            policy.weak_contrast_retry is None
            or evidence.positive
            or evidence.reason != "weak_contrast"
            or view.role != "color"
            or not self._cohesive(seeds, raw)
        ):
            return evidence
        if support is not None and not support():
            return evidence
        if not self._edge_support(seeds, roi, layer):
            return evidence
        return replace(
            self._half_cut(seeds, raw, roi, layer), branch="half_cut", fallback=True
        )

    def _edge_support(self, seeds, roi, layer):
        """Fraction of exterior rim sites within two cells of an observed edge."""
        p = self.policy
        raw_edges, _ = layer.edge_maps(p.edge_low, p.edge_high, p.edge_close)
        rim = cv2.dilate(seeds, np.ones((3, 3), np.uint8)) > seeds
        count = np.count_nonzero(rim)
        if not count:
            return False
        nearby = cv2.dilate(raw_edges[roi], np.ones((5, 5), np.uint8))
        return (
            np.count_nonzero(nearby[rim])
            >= p.weak_contrast_retry.minimum_edge_support * count
        )

    def _cohesive(self, seeds, raw):
        """Check whether seed cohesion is high enough to retry weak contrast."""
        fraction = self.policy.weak_contrast_retry.minimum_cohesion
        if not fraction:
            return True
        contours, _ = cv2.findContours(
            seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return False
        area = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
        return (
            area > 0
            and cv2.countNonZero(raw) >= fraction * area
            and max(map(cv2.contourArea, contours)) >= fraction * area
        )

    def _compact(self, contours, raw, seeds):
        """Use the original boundary thresholds on the already filled silhouette."""
        policy = cast(Boundary, self.boundary)
        area = cv2.countNonZero(seeds)
        if not contours or cv2.countNonZero(raw) < policy.minimum_observed * area:
            return False
        hull = cv2.convexHull(np.vstack(contours))
        width, height = cv2.minAreaRect(hull)[1]
        return max(
            map(cv2.contourArea, contours)
        ) >= policy.minimum_solidity * cv2.contourArea(
            hull
        ) and area >= policy.minimum_extent * (width + 1) * (height + 1)

    def _outline(self, seeds, roi, layer):
        """Check colour transitions across each side at two exterior distances."""
        bounds = cv2.boundingRect(seeds)
        sy, sx = roi
        if not self._inside_frame(bounds, sx.start, sy.start, layer):
            return False
        x, y, w, h = bounds
        # The exterior samples extend up to five cells beyond the rim.
        # Leave one further cell for partial pixels in a padded raster.
        margin = max(7, cast(Boundary, self.boundary).clear_margin_cells)
        if min(x, y, seeds.shape[1] - x - w, seeds.shape[0] - y - h) < margin:
            return False
        crop = np.s_[y - margin : y + h + margin, x - margin : x + w + margin]
        mask = seeds[crop]
        rim = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > mask
        rows, cols = np.nonzero(rim)
        if not len(rows):
            return False
        # Smooth the depth contour, then follow its inward normal at each
        # rim site. A small or ambiguous gradient cannot prove contrast.
        dx = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=7)[rows, cols]
        dy = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=7)[rows, cols]
        length = np.maximum(1.0, np.hypot(dx, dy))
        vertical = np.abs(dy) > np.abs(dx)
        sides = (
            vertical & (dy > 0),
            vertical & (dy < 0),
            ~vertical & (dx > 0),
            ~vertical & (dx < 0),
        )

        rows_in_crop, cols_in_crop = crop
        lab = layer.lab_region(
            np.s_[
                sy.start + rows_in_crop.start : sy.start + rows_in_crop.stop,
                sx.start + cols_in_crop.start : sx.start + cols_in_crop.stop,
            ]
        )

        def sample(offset):
            u = cols + np.rint(dx * (offset / length)).astype(np.intp)
            v = rows + np.rint(dy * (offset / length)).astype(np.intp)
            return mask[v, u] > 0, lab[v, u].astype(np.float32)

        inside, reference = sample(4.0)
        for distance, fraction in (
            (-3.0, self.p.contrast_fraction),
            (-5.0, cast(Boundary, self.boundary).outer_contrast_fraction),
        ):
            other, exterior = sample(distance)
            strong = (
                inside
                & ~other
                & (
                    np.sum((reference - exterior) ** 2, axis=1)
                    >= self.p.image_contrast**2
                )
            )
            if np.mean(strong) < fraction:
                return False
            for side in sides:
                if (
                    not side.any()
                    or np.mean(strong[side])
                    < cast(Boundary, self.boundary).weak_contrast_fraction
                ):
                    return False
        return True

    def _appearance(self, seeds, raw, roi, layer, support=None):
        policy = self.policy
        contours, _ = cv2.findContours(
            seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(seeds, contours, -1, 1, cv2.FILLED)
        floating = support is not None and not support()
        if floating:
            if not self._compact(contours, raw, seeds):
                return Evidence(None, "unsupported_fragment", branch="shape")
        elif (
            support is not None
            and layer.view.role == "color"
            and cv2.countNonZero(raw)
            >= cast(Boundary, self.boundary).minimum_area_cells
            and self._compact(contours, raw, seeds)
            and self._outline(seeds, roi, layer)
        ):
            return Evidence(
                self._expand(seeds.view(bool), roi, layer),
                "segmented",
                branch="outline",
            )
        sure = cv2.erode(seeds, np.ones((5, 5), np.uint8)).astype(bool)
        if np.count_nonzero(sure) < 5:
            return Evidence(None, "insufficient_seed")
        n = cv2.countNonZero(seeds)
        if min(n, seeds.size - n) < 5:
            return Evidence(None, "missing_background")
        indices = layer.appearance_indices(roi, policy.bins)
        if indices is None:
            return Evidence(None, "uniform_image")
        binary = _histogram_mask(
            indices, layer.view.image.ndim == 2, seeds.astype(bool), policy
        )
        mask = self._connected(binary, sure, 8)
        evidence = self._finish(mask, seeds, raw, roi, layer)
        if (
            floating
            or evidence.positive
            or evidence.reason in {"empty_mask", "seed_coverage"}
        ):
            return evidence

        # A thin colour bridge can connect a parcel to the frame. Recompute
        # four-connected regions without the barrier pixels. Restore one rim
        # cell only within the original foreground, then recheck every gate.
        refined = self._separate(mask, sure, roi, layer)
        if not np.array_equal(refined, mask):
            evidence = self._finish(refined, seeds, raw, roi, layer)
        return replace(evidence, branch="edge_refine", fallback=True)

    def _separate(self, mask, sure, roi, layer):
        p = self.policy
        _, barrier = layer.edge_maps(p.edge_low, p.edge_high, p.edge_close)
        regions = self._connected(mask & (barrier[roi] == 0), sure, 4)
        rim = cv2.dilate(regions.view(np.uint8), np.ones((3, 3), np.uint8))
        return rim.view(bool) & mask

    def partition_mask(self, view, pixels, mask):
        """Recheck a positive mask for leakage before testing child separation.

        A positive image may still include a neighbour. Retain the original if the
        narrower interpretation fails any gate. Only a subset can be used, so an
        accepted mask cannot lose its original crop clearance.
        """
        scale = self.p.visibility_grid_px
        layer = self.rasters[view.role, scale]
        raw = np.zeros(layer.shape, np.uint8)
        u, v = (pixels[:, :2] / scale).astype(np.intp).T
        raw[v, u] = 1
        seeds = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(seeds, contours, -1, 1, cv2.FILLED)
        sure = cv2.erode(seeds, np.ones((5, 5), np.uint8)).astype(bool) & mask
        if np.count_nonzero(sure) < 5:
            return mask
        whole = np.s_[0 : mask.shape[0], 0 : mask.shape[1]]
        refined = self._separate(mask, sure, whole, layer)
        if np.array_equal(refined, mask):
            return mask
        evidence = self._finish(refined, seeds, raw, whole, layer)
        return evidence.mask if evidence.positive else mask

    @staticmethod
    def _connected(binary, sure, connectivity):
        binary[sure] = True
        count, labels = cv2.connectedComponents(
            binary.view(np.uint8), connectivity=connectivity
        )
        keep = np.zeros(count, bool)
        keep[labels[sure]] = True
        keep[0] = False
        return keep[labels]

    def _finish(self, mask, seeds, raw, roi, layer):
        p = self.p
        sy, sx = roi
        bounds = cv2.boundingRect(mask.view(np.uint8))
        x, y, w, h = bounds
        if not w or not h:
            return Evidence(None, "empty_mask")
        if not self._inside_frame(bounds, sx.start, sy.start, layer):
            return Evidence(None, "frame_contact")
        # A component confined to this ROI can still touch the two inner
        # cells of the legacy three-cell band at an artificial boundary.
        if (
            (sx.start and x < 2)
            or (sy.start and y < 2)
            or (sx.stop < layer.shape[1] and x + w > mask.shape[1] - 2)
            or (sy.stop < layer.shape[0] and y + h > mask.shape[0] - 2)
        ):
            return Evidence(None, "roi_contact")
        if p.image_seed_fraction and np.count_nonzero(
            mask & raw
        ) < p.image_seed_fraction * cv2.countNonZero(raw):
            return Evidence(None, "seed_coverage")
        if p.image_explanation_fraction:
            explained = cv2.dilate(seeds, np.ones((3, 3), np.uint8))
            if (
                np.count_nonzero(mask & explained) / np.count_nonzero(mask)
                < p.image_explanation_fraction
            ):
                return Evidence(None, "unexplained_region")
        full = self._expand(mask, roi, layer)
        if p.image_contrast > 0 and not contrast(None, full, p, layer):
            return Evidence(None, "weak_contrast")
        return Evidence(full, "segmented")
