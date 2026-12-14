"""Observed coarse and image-grid proposals with support-aligned measurement."""
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from inspect import signature
from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from ..callbacks import CandidateResult, Components, PointCloud, Scene, Segment
from ..scene import CandidateDecision
from .geometry import detect, measure
from .numpy_ops import threshold_heights
from .proposals import image_height_proposals
from .refinement import expansion_parent, observed_proposal, refine_accepted
from .stereo import stereo_consistent_rows
from .support import PlaneWitness
from .visibility import Visibility


def _measurement_candidates(scene, candidates, evidence):
    """Select measurement rows only after the original target is validated.

    This is analogous to geometric outlier rejection inside measure, while the images
    are still available in find_candidates. It cannot promote an ineligible target,
    replace scene geometry or infer missing surfaces.
    """
    if evidence is None:
        return candidates
    result = []
    for candidate in candidates:
        if candidate.decision != "eligible":
            result.append(candidate)
            continue
        rows = stereo_consistent_rows(
            scene, candidate.segment.point_indices, **evidence
        )
        result.append(
            CandidateResult(Segment(rows), "eligible")
            if len(rows) >= 3
            else CandidateResult(candidate.segment, "uncertain")
        )
    return result


def create_components(configuration: dict) -> Components:
    """Keep proposal geometry independent from output measurement tuning.

    ``measurement`` retains its original detection-side meaning: the hybrid
    detector calls it for usability, duplicates and proposal replacement.
    ``output_measurement`` overrides only the final measurement callback.
    """
    detection_configuration = deepcopy(configuration)
    output = detection_configuration.pop("output_measurement", None)
    components = _create_detection_components(detection_configuration)
    if output is None:
        return components
    from .measurement import measure as output_measure
    from .measurement import measure_in_observed_frame

    parameters = dict(detection_configuration["measurement"])
    parameters.update(output)
    observed_frame = parameters.pop("observed_local_frame", False)
    if type(observed_frame) not in (bool,):
        raise ValueError("observed_local_frame must be boolean")
    signature(output_measure).bind(None, None, **parameters)

    def refined_measure(parcel, plane):
        cuboid = (
            measure_in_observed_frame(parcel, plane, **parameters)
            if observed_frame
            else output_measure(parcel, plane, **parameters)
        )
        # An optional refinement must not discard an observation for which
        # the unchanged seed geometry remains usable. Exceptions stay explicit.
        return components.measure(parcel, plane) if cuboid is None else cuboid

    return Components(
        components.find_candidates, refined_measure, components.estimate_plane
    )


def _create_detection_components(configuration: dict) -> Components:
    evidence_stage = configuration.get("point_evidence_stage", "before_validation")
    if evidence_stage not in {"before_validation", "after_eligibility"}:
        raise ValueError("Invalid point_evidence_stage")
    post_evidence = (
        configuration.get("point_evidence")
        if evidence_stage == "after_eligibility"
        else None
    )
    if post_evidence is not None:
        signature(stereo_consistent_rows).bind(None, None, **post_evidence)
    if configuration.get("proposal", {}).get("method") == "hybrid_image_height":
        base_configuration = deepcopy(configuration)
        base_configuration["proposal"] = {"method": "voxel"}
        base_configuration["pipeline"] = deepcopy(
            configuration["hybrid"]["base_pipeline"]
        )
        base_configuration["visibility"].update(
            configuration["hybrid"].get("base_visibility", {})
        )
        image_configuration = deepcopy(configuration)
        image_configuration["proposal"]["method"] = "image_height"
        if post_evidence is not None:
            # Keep original eligibility and duplicate decisions independent of
            # measurement-only point rejection; apply it once after the union.
            base_configuration.pop("point_evidence", None)
            image_configuration.pop("point_evidence", None)
        base = _create_detection_components(base_configuration)
        images = [_create_detection_components(image_configuration)]
        primary_role = image_configuration["proposal"].get("view_role", "color")
        roles = [primary_role]
        proposal_configurations = [
            dict(image_configuration["proposal"], view_role=primary_role)
        ]
        signatures = {
            json.dumps(proposal_configurations[0], sort_keys=True, allow_nan=False)
        }
        additions = configuration["hybrid"].get("additional_proposals", [])
        if not isinstance(additions, list):
            raise ValueError("additional_proposals must be a list")
        allowed = set(signature(image_height_proposals).parameters) - {
            "scene",
            "foreground_max_height_mm",
        }
        for overrides in additions:
            if not isinstance(overrides, dict) or not set(overrides) <= allowed:
                raise ValueError("Invalid additional proposal parameters")
            role = overrides.get("view_role")
            if role not in {"color", "left", "right"}:
                raise ValueError("Additional proposals require a retained view role")
            alternative = deepcopy(image_configuration)
            alternative["proposal"].update(overrides)
            identity = json.dumps(
                alternative["proposal"], sort_keys=True, allow_nan=False
            )
            if identity in signatures:
                raise ValueError("Additional proposal configurations must be distinct")
            signatures.add(identity)
            images.append(_create_detection_components(alternative))
            roles.append(role)
            proposal_configurations.append(alternative["proposal"])
        refinement = configuration["hybrid"].get("refinement")
        fine = None
        if refinement is not None:
            fine_configuration = deepcopy(base_configuration)
            fine_configuration["detection"].update(refinement["detection"])
            if fine_configuration["detection"]["foreground_max_height_mm"] is not None:
                raise ValueError(
                    "Fine refinement requires a disabled upper height cutoff"
                )
            fine_configuration["pipeline"].update(
                point_stride=1, fallback_point_stride=1
            )
            fine = _create_detection_components(fine_configuration)
        overlap = configuration["hybrid"]["duplicate_overlap_fraction"]
        if not 0 < overlap <= 1:
            raise ValueError("duplicate_overlap_fraction must be in (0, 1]")
        expansion = configuration["hybrid"].get("image_expansion")
        if expansion is not None:
            signature(expansion_parent).bind(None, None, None, **expansion)

        hybrid_trace = {}

        def hybrid_find(scene: Scene) -> list[CandidateResult]:
            coarse = base.find_candidates(scene)
            original_count = len(coarse)
            refinement_trace = {}
            if fine is not None:
                coarse, refinement_trace = refine_accepted(
                    scene,
                    coarse,
                    fine,
                    base.measure,
                    **{
                        k: v
                        for k, v in cast(dict, refinement).items()
                        if k != "detection"
                    },
                )
            accepted, retained = [], []
            for position, candidate in enumerate(coarse):
                if candidate.decision != "eligible":
                    continue
                rows = candidate.segment.point_indices
                if (
                    base.measure(
                        PointCloud(scene.cloud.xyz_mm[rows], scene.cloud.frame),
                        scene.plane,
                    )
                    is None
                ):
                    continue
                accepted.append(rows)
                if expansion is not None:
                    observation = observed_proposal(
                        scene, candidate, base.measure, position, replaceable=True
                    )
                    retained.append(observation)
            radius = configuration["hybrid"].get("duplicate_radius_mm", 0.0)
            near_fraction = configuration["hybrid"].get("duplicate_near_fraction", 1.0)
            if radius < 0 or not 0 < near_fraction <= 1:
                raise ValueError("Invalid geometric duplicate parameters")
            trees = (
                [cKDTree(scene.cloud.xyz_mm[old]) for old in accepted] if radius else []
            )
            result = list(coarse)
            witness_parameters = configuration["hybrid"].get("plane_witness")
            witness = None
            witness_abstentions = 0
            image_count = 0
            replaced_count = 0
            expansion_options = []
            view_counts = {}
            pass_counts = []
            for view_index, image in enumerate(images):
                image_candidates = image.find_candidates(scene)
                image_count += len(image_candidates)
                role = roles[view_index]
                view_counts[role] = view_counts.get(role, 0) + len(image_candidates)
                pass_counts.append(
                    {
                        "view_role": role,
                        "configuration": proposal_configurations[view_index],
                        "candidate_count": len(image_candidates),
                    }
                )
                newly_accepted = []
                for candidate in image_candidates:
                    rows = candidate.segment.point_indices
                    duplicate = any(
                        np.intersect1d(rows, old, assume_unique=True).size
                        >= overlap * len(old)
                        for old in accepted
                    )
                    if not duplicate and trees:
                        sample = rows[
                            np.linspace(
                                0, len(rows) - 1, min(len(rows), 4096), dtype=int
                            )
                        ]
                        points = scene.cloud.xyz_mm[sample]
                        duplicate = any(
                            np.mean(tree.query(points, k=1)[0] <= radius)
                            >= near_fraction
                            for tree in trees
                        )
                    observation = None
                    # Expansion is an opt-in alternative to dropping a larger
                    # image observation as a duplicate of a coarse fragment.
                    # The original full proposal must pass ordinary visibility,
                    # measurement and plane-witness checks before replacement.
                    if not duplicate or expansion is not None:
                        if (
                            candidate.decision == "eligible"
                            and witness_parameters is not None
                        ):
                            if witness is None:
                                witness = PlaneWitness(scene, **witness_parameters)
                            if witness.has_competing_plane_evidence(
                                scene.cloud.xyz_mm[rows]
                            ):
                                candidate = CandidateResult(
                                    candidate.segment, "uncertain"
                                )
                                witness_abstentions += 1
                        if expansion is not None:
                            observation = observed_proposal(
                                scene, candidate, base.measure, len(result)
                            )
                            if duplicate and observation is not None:
                                expansion_options.append((candidate, observation))
                    if not duplicate:
                        result.append(candidate)
                        if observation is not None:
                            retained.append(observation)
                        if (
                            view_index + 1 < len(images)
                            and candidate.decision == "eligible"
                            and base.measure(
                                PointCloud(scene.cloud.xyz_mm[rows], scene.cloud.frame),
                                scene.plane,
                            )
                            is not None
                        ):
                            newly_accepted.append(rows)
                # Preserve primary-pass behavior. Between proposal passes,
                # suppress only against retained usable/eligible observations.
                if view_index + 1 < len(images):
                    accepted.extend(newly_accepted)
                    if radius:
                        trees.extend(
                            cKDTree(scene.cloud.xyz_mm[rows]) for rows in newly_accepted
                        )
            # Resolve expansion only after ordinary composition from ALL views.
            # A later retained observation must veto an overlapping expansion
            # just as an earlier one does. Normal duplicate suppression above
            # remains independent of optional replacements.
            for candidate, observation in expansion_options:
                replacement = expansion_parent(
                    scene, observation, retained, **cast(dict, expansion)
                )
                if replacement is None:
                    continue
                result[replacement] = candidate
                observation["result_index"] = replacement
                retained = [
                    old for old in retained if old["result_index"] != replacement
                ]
                retained.append(observation)
                replaced_count += 1
            hybrid_trace.update(
                original_base_candidate_count=original_count,
                refinement=refinement_trace,
                plane_witness_abstentions=witness_abstentions,
                base_candidate_count=len(coarse),
                image_candidate_count=image_count,
                image_candidates_by_view=view_counts,
                image_candidates_by_pass=pass_counts,
                suppressed_duplicate_count=(
                    len(coarse) + image_count - len(result) - replaced_count
                ),
                replaced_coarse_fragment_count=replaced_count,
                emitted_supplemental_count=len(result) - len(coarse),
                base_strides=getattr(base.find_candidates, "trace", {}).get(
                    "last_strides", ()
                ),
            )
            return _measurement_candidates(scene, result, post_evidence)

        hybrid_find.trace = hybrid_trace
        return Components(hybrid_find, base.measure)
    detection = configuration["detection"]
    measurement = configuration["measurement"]
    visibility_parameters = dict(configuration["visibility"])
    retired = visibility_parameters.pop("occlusion_include_boundary_neighbors", True)
    if type(retired) not in (bool,):
        raise ValueError("occlusion_include_boundary_neighbors must be boolean")
    if not retired:
        warnings.warn(
            "The interior-only occlusion trial is retired; current source keeps "
            "exterior occlusion evidence. Replay historical trials only with "
            "their pinned source archive; prior scores do not apply here.",
            RuntimeWarning,
            stacklevel=2,
        )
    visibility = Visibility(**visibility_parameters)
    signature(detect).bind(None, **detection)
    signature(measure).bind(None, None, **measurement)
    point_evidence = (
        configuration.get("point_evidence")
        if evidence_stage == "before_validation"
        else None
    )
    if point_evidence is not None:
        signature(stereo_consistent_rows).bind(None, None, **point_evidence)
    proposal = configuration.get("proposal", {})
    pipeline = configuration.get("pipeline", {})
    parallel = pipeline.get("parallel_validation", False)
    workers = pipeline.get("workers", 4)
    if type(workers) not in (int,) or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 to 8")
    if os.environ.get("BOXLAB_MAX_WORKERS") == "1":
        workers = 1
    point_stride = pipeline.get("point_stride", 1)
    fallback_stride = pipeline.get("fallback_point_stride", point_stride)
    sampling_pattern = pipeline.get("sampling_pattern", "stride")
    min_scene_points = pipeline.get("min_scene_points", 16384)
    if type(min_scene_points) not in (int,) or min_scene_points < 1:
        raise ValueError("min_scene_points must be a positive integer")
    if sampling_pattern not in ("stride", "stratified"):
        raise ValueError("sampling_pattern must be stride or stratified")
    for name, value in (
        ("point_stride", point_stride),
        ("fallback_point_stride", fallback_stride),
    ):
        if type(value) not in (int,) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if fallback_stride > point_stride:
        raise ValueError("fallback_point_stride must not exceed point_stride")
    if (
        type(visibility.projection_stride) not in (int,)
        or visibility.projection_stride < 1
    ):
        raise ValueError("projection_stride must be a positive integer")

    def find_at_stride(scene: Scene, stride: int) -> list[CandidateResult]:
        appearance_scene = scene
        rows = None
        if stride != 1:
            if sampling_pattern == "stride":
                points = scene.cloud.xyz_mm[::stride]
            else:
                rows = np.arange(0, len(scene.cloud.xyz_mm), stride, dtype=np.int32)
                blocks = np.arange(len(rows), dtype=np.uint64)
                mixed = blocks * np.uint64(2654435761)
                mixed ^= mixed >> np.uint64(16)
                rows = np.minimum(
                    rows.astype(np.int64)
                    + (mixed % np.uint64(stride)).astype(np.int64),
                    len(scene.cloud.xyz_mm) - 1,
                ).astype(np.int32)
                points = scene.cloud.xyz_mm[rows]
                points.flags.writeable = False
            scene = Scene(
                PointCloud(points, scene.cloud.frame), scene.plane, scene.views
            )
        thresholds = tuple(
            value
            for value in (
                detection["foreground_min_height_mm"],
                detection["foreground_max_height_mm"],
                visibility.occlusion_min_height_mm,
            )
            if value is not None
        )
        with ThreadPoolExecutor(max_workers=workers) as projection_pool:
            heights = threshold_heights(scene, thresholds)
            visibility.begin(
                scene,
                detection["foreground_min_height_mm"],
                projection_pool,
                heights=heights,
            )
            if proposal.get("method", "voxel") == "image_height":
                segments = image_height_proposals(
                    scene,
                    foreground_min_height_mm=proposal.get(
                        "foreground_min_height_mm",
                        detection["foreground_min_height_mm"],
                    ),
                    foreground_max_height_mm=detection["foreground_max_height_mm"],
                    **{
                        k: v
                        for k, v in proposal.items()
                        if k not in {"method", "foreground_min_height_mm"}
                    },
                )
            elif proposal.get("method", "voxel") == "voxel":
                segments = detect(scene, heights=heights, **detection)
            else:
                raise ValueError("Unknown proposal method")
            if point_evidence is not None:
                filtered = []
                original_points = sum(len(s.point_indices) for s in segments)
                for segment in segments:
                    selected = stereo_consistent_rows(
                        scene, segment.point_indices, **point_evidence
                    )
                    if len(selected) >= 3:
                        filtered.append(Segment(selected))
                trace["point_evidence"] = {
                    "original_proposals": len(segments),
                    "retained_proposals": len(filtered),
                    "original_points": original_points,
                    "retained_points": sum(len(s.point_indices) for s in filtered),
                }
                segments = filtered
            visibility.prepare(
                scene, segments, pool=projection_pool, appearance_scene=appearance_scene
            )
            if parallel and len(segments) > 1:
                decisions = list(
                    projection_pool.map(
                        partial(visibility.validate_candidate, scene), segments
                    )
                )
            else:
                decisions = [
                    visibility.validate_candidate(scene, segment)
                    for segment in segments
                ]
        return [
            CandidateResult(
                (
                    Segment(
                        rows[segment.point_indices]
                        if rows is not None
                        else segment.point_indices * stride
                    )
                    if stride != 1
                    else segment
                ),
                cast(CandidateDecision, decision),
            )
            for segment, decision in zip(segments, decisions)
        ]

    trace: dict = {"last_strides": ()}

    def find_candidates(scene: Scene) -> list[CandidateResult]:
        if len(scene.cloud.xyz_mm) > np.iinfo(np.int32).max + 1:
            raise ValueError("Cloud has too many rows for int32 segment indices")
        limit = max(1, len(scene.cloud.xyz_mm) // min_scene_points)
        initial = min(point_stride, limit)
        fallback = min(fallback_stride, limit)
        candidates = find_at_stride(scene, initial)
        passes = [initial]
        if fallback != initial and not any(
            c.decision == "eligible" for c in candidates
        ):
            candidates = find_at_stride(scene, fallback)
            passes.append(fallback)
        trace["last_strides"] = tuple(passes)
        return _measurement_candidates(scene, candidates, post_evidence)

    find_candidates.trace = trace
    return Components(find_candidates, partial(measure, **measurement))
