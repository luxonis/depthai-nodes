"""Supplied-plane hybrid parcel detector and point-only dimensioner."""

from functools import partial

import numpy as np

from ..callbacks import Components
from .calibration import stack_models
from .detection import find_candidates
from .geometry import measure


def _network(spec, features, divisor=1):
    if len(spec) != 6 and not (len(spec) == 8 and divisor == 1024):
        raise ValueError("Expected feature normalization and affine layers")
    arrays = tuple(np.asarray(data, dtype=float) for data in spec)
    width = arrays[3].size
    shapes = [(features,), (features,), (features, width), (width,)]
    if len(spec) == 8:
        # Some residual fits include one more small tanh layer.
        next_width = arrays[5].size
        shapes.extend([(width, next_width), (next_width,)])
        width = next_width
    shapes.extend([(width,), (1,)])
    if (
        not width
        or not arrays[3].size
        or any(a.shape != s or not np.isfinite(a).all() for a, s in zip(arrays, shapes))
    ):
        raise ValueError("Invalid network")
    if (arrays[1] <= 0).any():
        raise ValueError("Invalid feature scale")
    if divisor != 1:
        arrays = arrays[:2] + (arrays[2] / divisor,) + arrays[3:]
    return arrays


def create_components(configuration):
    params = configuration.copy()
    samples = params.pop("sample_count")
    cutoff = params.pop("minimum_score")
    if type(samples) is not int or samples < 1 or not 0 < cutoff < 1:
        raise ValueError("Invalid sampling or proposal threshold")
    geometry = _network(params.pop("proposal"), 42)
    appearance = _network(params.pop("appearance"), 55)
    contour = params.pop("contour", None)
    optional = {}
    if contour is not None:
        contour_cutoff = params.pop("contour_cutoff")
        contour_penalty = params.pop("contour_penalty")
        if not (0 < contour_cutoff < 1 and 0 <= contour_penalty < 1):
            raise ValueError("Invalid contour ranking settings")
        optional = {
            "contour": _network(contour, 62),
            "contour_cutoff": contour_cutoff,
            "contour_penalty": contour_penalty,
        }
    agreement = params.pop("agreement", None)
    if agreement is not None:
        weight, minimum, recover = (
            agreement["weight"],
            agreement["minimum"],
            agreement["recover"],
        )
        if not (0 <= weight <= 1 and 0 <= minimum < recover <= 1):
            raise ValueError("Invalid cross-scale thresholds")
        if "networks" in agreement:
            models = tuple(_network(m, 161) for m in agreement["networks"])
            if len(models) != 2:
                raise ValueError("Expected two surface rankers")
        else:
            models = (_network(agreement["network"], 92),)
        optional["agreement"] = (models, weight, minimum, recover)
    spec = params.pop("calibration")
    fit = measure
    if spec is not None:
        spec = spec.copy()
        profile = spec.pop("profile", "compact")
        shapes = {
            "compact": (75, 78),
            "surface": (94, 102),
            "tilt": (135, 140),
            "continuity": (193, 239),
        }
        if profile not in shapes:
            raise ValueError("Invalid descriptor profile")
        vertical, horizontal = shapes[profile]
        limit = 5 if profile == "continuity" else 4
        if (
            set(spec) != {"gain", "h", "w"}
            or not 1 <= len(spec["h"]) <= limit
            or not 1 <= len(spec["w"]) <= limit
        ):
            raise ValueError("Invalid calibration specification")
        gain = np.asarray(spec["gain"], float)
        if (
            gain.shape != (3,)
            or not np.isfinite(gain).all()
            or np.any((gain < 0) | (gain > 1.5))
            or gain[0] != gain[1]
        ):
            raise ValueError("Invalid residual gain")
        # The continuity profile stores only the first weight matrix in
        # fixed point. Convert once when constructing the component.
        divisor = 1024 if profile == "continuity" else 1
        hnet = tuple(_network(n, vertical, divisor) for n in spec["h"])
        wnet = tuple(_network(n, horizontal, divisor) for n in spec["w"])
        fit = partial(
            measure, calibration=(gain, stack_models(hnet), stack_models(wnet), profile)
        )
    if params:
        raise ValueError("Unexpected settings")
    detect = partial(
        find_candidates,
        sample_count=samples,
        cutoff=cutoff,
        geometry=geometry,
        appearance=appearance,
        **optional,
    )
    return Components(detect, fit)
