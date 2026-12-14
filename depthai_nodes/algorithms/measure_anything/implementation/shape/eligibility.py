"""A second image-boundary opinion on otherwise unresolved A proposals.

A's proposals, original point rows and existing positive/partial decisions are
preserved. A's global projection risks and same-view framing/observed-occlusion checks
remain in force. Only the image-boundary opinion is replaced. D sees the complete
original scene and never calls its footprint or height estimator.
"""

import math
from copy import deepcopy
from dataclasses import replace

from ..callbacks import CandidateResult, project_points
from ..refinement.visibility import Visibility
from ..segmentation import Algorithm, Parameters


class SerialMap:
    """The existing visibility cache accepts a map interface; keep it serial."""

    @staticmethod
    def map(function, values):
        return map(function, values)


class EligibilityRescue:
    def __init__(self, original, a_parameters, visibility_parameters):
        self.original = original
        self.risk = Algorithm(Parameters(**deepcopy(a_parameters)))
        # Reuse the frozen A eligibility implementation, skipping only its
        # GrabCut image-boundary stage. All depth/framing logic stays intact.
        self.depth_safety = Algorithm(
            replace(self.risk.p, visibility_mode="depth_only")
        )
        if not isinstance(visibility_parameters, dict):
            raise ValueError("Visibility rescue needs complete visibility parameters")
        parameters = deepcopy(visibility_parameters)
        self.minimum_clear_views = parameters.pop("minimum_clear_views", 1)
        if (
            type(self.minimum_clear_views) not in (int,)
            or not 1 <= self.minimum_clear_views <= 3
        ):
            raise ValueError("Visibility rescue needs one to three clear views")
        if (
            type(parameters.get("frame_margin_px")) not in (int,)
            or parameters["frame_margin_px"] < 0
        ):
            raise ValueError("Visibility frame margin must be a nonnegative integer")
        parameters["frame_margin_px"] = max(
            parameters["frame_margin_px"], math.ceil(self.risk.p.image_margin_px)
        )
        self.visibility = Visibility(**parameters)
        self.last_trace = {}

    def find(self, scene):
        candidates = self.original.find_candidates(scene)
        cache = {}
        checked = []
        vetoed = []
        for index, candidate in enumerate(candidates):
            if candidate.decision != "uncertain":
                continue
            rows = candidate.segment.point_indices
            if (
                self.risk.depth_frame_risk(scene, rows)
                or self.risk.virtual_perspective_risk(scene, rows)
                or self.risk.metric_occlusion_risk(scene, rows, cache)
            ):
                vetoed.append(index)
            else:
                checked.append(index)
        trace: dict = dict(
            a_risk_veto_indices=vetoed, second_opinions=[], promoted_indices=[]
        )
        self.last_trace = trace
        if not checked:
            return candidates
        result = list(candidates)
        try:
            # pool=None would create a three-view ThreadPoolExecutor inside the
            # frozen D helper. An explicit serial map avoids hidden workers.
            self.visibility.prepare(
                scene, [c.segment for c in candidates], pool=SerialMap()
            )
            # D's cache is valid only for disjoint original proposals. Refuse
            # a rescue if preparation could not establish exact membership.
            if (
                self.visibility._cache.get("scene") is not scene
                or "labels" not in self.visibility._cache
            ):
                trace["cache_unavailable"] = True
                return result
            clear_counts = dict.fromkeys(checked, 0)
            for view in scene.views:
                projected = project_points(scene.cloud.xyz_mm, view)
                single_view = replace(scene, views=(view,))
                view_depth_cache = {}
                for index in checked:
                    candidate = candidates[index]
                    safety = self.depth_safety.eligibility(
                        single_view,
                        candidate.segment.point_indices,
                        [projected],
                        view_depth_cache,
                    )
                    if safety != "eligible":
                        trace["second_opinions"].append(
                            dict(
                                index=index, view=view.role, a_depth=safety, d_view=None
                            )
                        )
                        continue
                    label = index + 1
                    grids = self.visibility._grids(scene, view, label)
                    decision = self.visibility._view_decision(
                        view,
                        None,
                        None,
                        None,
                        scene.plane,
                        grids=grids,
                        frame_mask=self.visibility._cache.get(
                            "frame_appearance", {}
                        ).get(id(view)),
                    )
                    trace["second_opinions"].append(
                        dict(
                            index=index, view=view.role, a_depth=safety, d_view=decision
                        )
                    )
                    if decision == "clear":
                        clear_counts[index] += 1
            trace["clear_view_counts"] = clear_counts
            for index, count in clear_counts.items():
                if count >= self.minimum_clear_views:
                    result[index] = CandidateResult(
                        candidates[index].segment, "eligible"
                    )
                    trace["promoted_indices"].append(index)
        finally:
            # Measurement is independent, and does not need full-scene grids.
            self.visibility._cache.clear()
        return result
