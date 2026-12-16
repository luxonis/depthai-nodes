"""A v066 detection and footprint with an independent output-height estimator.

The detector instance is never patched: its private geometry remains A's. The
output callback copies only height from D. Optional output footprint overrides
and a same-view image-boundary rescue are independently configured experiments.
D's base, orientation and footprint never replace A's output.
"""

from copy import deepcopy
from dataclasses import replace

from .. import refinement, segmentation
from ..callbacks import Components
from .eligibility import EligibilityRescue
from .height import HeightEstimator

FOOTPRINT_OVERRIDES = {
    "extent_quantile",
    "grid_mm",
    "measurement_neighbors",
    "measurement_radius_mm",
    "measurement_mode",
    "footprint_opening_cells",
    "outlier_voxel_mm",
    "outlier_radius_mm",
    "outlier_neighbor_voxels",
    "edge_cell_mm",
    "edge_band_mm",
    "edge_window_mm",
    "edge_quantile",
    "minimum_edge_cells",
    "flat_outline_ratio",
}


def create_components(configuration: dict) -> Components:
    if set(configuration) in (
        {"a", "height", "footprint"},
        {"a", "height", "footprint", "visibility_rescue"},
        {"a", "height", "footprint", "partial_partition"},
    ):
        return isolated_components(configuration)
    if set(configuration) != {"a", "d"}:
        raise ValueError("Expected complete A and D configurations")
    a = segmentation.create_components(deepcopy(configuration["a"]))
    d = refinement.create_components(deepcopy(configuration["d"]))

    def measure(parcel, plane):
        footprint = a.measure(parcel, plane)
        if footprint is None:
            return None
        height_result = d.measure(parcel, plane)
        return replace(
            footprint,
            height_mm=None if height_result is None else height_result.height_mm,
        )

    return Components(a.find_candidates, measure, a.estimate_plane)


def isolated_components(configuration):
    """Keep the detector's instance and parameters independent of output fits."""
    overrides = configuration["footprint"]
    if not isinstance(overrides, dict) or set(overrides) - FOOTPRINT_OVERRIDES:
        raise ValueError("Unknown footprint output parameters")
    a = segmentation.create_components(deepcopy(configuration["a"]))
    output_parameters = deepcopy(configuration["a"])
    output_parameters.update(deepcopy(overrides))
    footprint = segmentation.create_components(output_parameters) if overrides else a
    height = HeightEstimator(deepcopy(configuration["height"]))

    def measure(parcel, plane):
        result = footprint.measure(parcel, plane)
        if result is None and overrides:
            result = a.measure(parcel, plane)
        if result is None:
            return None
        return replace(result, height_mm=height(parcel, plane))

    find = a.find_candidates
    if "partial_partition" in configuration:
        from .partial_partition import PartialPartition

        parameters = configuration["partial_partition"]
        if (
            not isinstance(parameters, dict)
            or set(parameters)
            != {
                "maximum_cross_fraction",
                "minimum_cross_cells",
                "lower_support_quantile",
            }
            or parameters["lower_support_quantile"] is None
        ):
            raise ValueError(
                "Complete observed partial-partition parameters are required"
            )
        find = PartialPartition(
            a.find_candidates.__self__.p, **deepcopy(parameters)
        ).find_candidates
    if "visibility_rescue" in configuration:
        find = EligibilityRescue(
            a, configuration["a"], configuration["visibility_rescue"]
        ).find
    return Components(find, measure, a.estimate_plane)
