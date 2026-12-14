"""Retain an observed eligible child beside uncertain neighbors.

Every child keeps A's unchanged eligibility decision. A new partial partition requires
same-view A eligibility and a closed foreground that excludes other children's actual
observed pixels. No reference geometry enters this module.
"""

import math
from dataclasses import replace
from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from ..callbacks import PointCloud, sha256
from ..segmentation import Algorithm


class PartialPartition(Algorithm):
    def __init__(
        self,
        parameters,
        *,
        maximum_cross_fraction=0.05,
        minimum_cross_cells=25,
        lower_support_quantile=None,
    ):
        super().__init__(parameters)
        if (
            parameters.visibility_mode != "grabcut"
            or parameters.partition_radius_mm is None
            or isinstance(maximum_cross_fraction, bool)
            or not math.isfinite(maximum_cross_fraction)
            or not 0 <= maximum_cross_fraction <= 0.5
            or type(minimum_cross_cells) not in (int,)
            or minimum_cross_cells < 1
            or (
                lower_support_quantile is not None
                and (
                    isinstance(lower_support_quantile, bool)
                    or not math.isfinite(lower_support_quantile)
                    or not 0 < lower_support_quantile < 0.5
                )
            )
        ):
            raise ValueError(
                "Expected guarded GrabCut partitions and finite observed-pixel limits"
            )
        self.maximum_cross_fraction = maximum_cross_fraction
        self.minimum_cross_cells = minimum_cross_cells
        self.lower_support_quantile = lower_support_quantile
        self.last_trace = []

    def find_candidates(self, scene):
        self.last_trace = []
        return super().find_candidates(scene)

    def observed_lower_height(self, scene, rows):
        xyz = scene.cloud.xyz_mm[rows]
        height = xyz @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
        _, inverse, counts = np.unique(
            np.floor(xyz / self.p.spatial_voxel_mm).astype(np.int64),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        voxel_height = np.bincount(inverse, weights=height) / counts
        return float(
            np.quantile(
                voxel_height, cast(float, self.lower_support_quantile), method="linear"
            )
        )

    def closed_child_independence(self, scene, children, decisions, projections):
        evidence = []
        for index, decision in enumerate(decisions):
            if decision != "eligible":
                continue
            accepted = None
            for view, projection in zip(scene.views, projections, strict=True):
                # This invokes the same A guards on this one complete view,
                # retaining the full cloud and original calibrated depth view.
                one_view = replace(scene, views=(view,))
                if (
                    self.eligibility(one_view, children[index], [projection], {})
                    != "eligible"
                ):
                    continue
                foreground = self.image_complete(
                    view, projection[children[index]], return_mask=True
                )
                if (
                    not isinstance(foreground, np.ndarray)
                    or foreground.ndim != 2
                    or not foreground.any()
                ):
                    continue
                h, w = view.image.shape[:2]
                scale = np.array([w / foreground.shape[1], h / foreground.shape[0]])
                checks = []
                for other, rows in enumerate(children):
                    if other == index:
                        continue
                    pixels = projection[rows]
                    finite = np.isfinite(pixels).all(axis=1) & (pixels[:, 2] > 0)
                    if not finite.all():
                        break
                    visible = (
                        (pixels[:, 0] >= 0)
                        & (pixels[:, 0] < w)
                        & (pixels[:, 1] >= 0)
                        & (pixels[:, 1] < h)
                    )
                    cells = np.unique(
                        np.floor(pixels[visible, :2] / scale).astype(np.int64), axis=0
                    )
                    if len(cells) < self.minimum_cross_cells:
                        break
                    fraction = float(np.mean(foreground[cells[:, 1], cells[:, 0]]))
                    if fraction > self.maximum_cross_fraction:
                        break
                    checks.append(
                        dict(
                            other_child=other,
                            observed_unique_cells=len(cells),
                            cross_fraction=fraction,
                        )
                    )
                if len(checks) == len(children) - 1:
                    accepted = dict(
                        child=index, view_role=view.role, other_observations=checks
                    )
                    break
            if accepted is None:
                return None
            evidence.append(accepted)
        return evidence

    def partial_children(self, scene, parent, projections, cache):
        p = self.p
        xyz = scene.cloud.xyz_mm[parent]
        fine = Algorithm(
            replace(
                p, spatial_radius_mm=p.partition_radius_mm, partition_radius_mm=None
            )
        )
        local = replace(scene, cloud=PointCloud(xyz, scene.cloud.frame))
        seeds = fine.spatial_proposals(local)
        parent_voxels = len(
            np.unique(np.floor(xyz / p.spatial_voxel_mm).astype(np.int64), axis=0)
        )
        seeds = [
            rows
            for rows in seeds
            if len(
                np.unique(
                    np.floor(xyz[rows] / p.spatial_voxel_mm).astype(np.int64), axis=0
                )
            )
            >= p.partition_minimum_child_fraction * parent_voxels
        ]
        if len(seeds) < 2 or sum(
            map(len, seeds)
        ) < p.partition_minimum_seed_coverage * len(parent):
            return None
        seed_rows = np.concatenate(seeds)
        groups = np.concatenate(
            [np.full(len(rows), i, np.int32) for i, rows in enumerate(seeds)]
        )
        voxels, inverse, counts = np.unique(
            np.column_stack(
                (groups, np.floor(xyz[seed_rows] / p.spatial_voxel_mm).astype(np.int64))
            ),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        centers = np.column_stack(
            [np.bincount(inverse, weights=c) / counts for c in xyz[seed_rows].T]
        )
        _, nearest = cKDTree(centers).query(xyz, workers=1)
        assignment = voxels[nearest, 0].astype(np.int32)
        assignment[seed_rows] = groups
        children = [parent[assignment == i] for i in range(len(seeds))]
        decisions = [
            self.eligibility(scene, rows, projections, cache) for rows in children
        ]
        # All-eligible partitions retain A's existing independent-foreground
        # veto. Only the mixed eligible/uncertain situation is investigated.
        if set(decisions) != {"eligible", "uncertain"}:
            return None
        lower_evidence = None
        if self.lower_support_quantile is not None:
            parent_lower = self.observed_lower_height(scene, parent)
            checks = []
            for index, (rows, decision) in enumerate(
                zip(children, decisions, strict=True)
            ):
                if decision == "eligible":
                    lower = self.observed_lower_height(scene, rows)
                    checks.append(
                        dict(
                            child=index,
                            lower_height_mm=lower,
                            gap_from_parent_mm=lower - parent_lower,
                        )
                    )
            lower_evidence = dict(
                parent_lower_height_mm=parent_lower,
                quantile=self.lower_support_quantile,
                voxel_mm=p.spatial_voxel_mm,
                maximum_gap_mm=p.partition_radius_mm,
                children=checks,
            )
            if any(row["gap_from_parent_mm"] > p.partition_radius_mm for row in checks):
                self.last_trace.append(
                    dict(
                        parent_indices_sha256=sha256(parent.tobytes()),
                        child_decisions=decisions,
                        child_point_counts=list(map(len, children)),
                        accepted=False,
                        rejection="observed_lower_layer",
                        observed_lower_evidence=lower_evidence,
                        closed_foreground_evidence=None,
                    )
                )
                return None
        evidence = self.closed_child_independence(
            scene, children, decisions, projections
        )
        self.last_trace.append(
            dict(
                parent_indices_sha256=sha256(parent.tobytes()),
                child_decisions=decisions,
                child_point_counts=list(map(len, children)),
                accepted=evidence is not None,
                closed_foreground_evidence=evidence,
                observed_lower_evidence=lower_evidence,
            )
        )
        return children if evidence is not None else None

    def partition_proposals(self, scene, parents, projections, scene_depth_cache):
        original = super().partition_proposals(
            scene, parents, projections, scene_depth_cache
        )
        parent_map = {sha256(rows.tobytes()): rows for rows in parents}
        result = []
        for rows in original:
            parent = parent_map.get(sha256(rows.tobytes()))
            if parent is None or not np.array_equal(parent, rows):
                result.append(rows)
                continue
            children = self.partial_children(
                scene, parent, projections, scene_depth_cache
            )
            result.extend(children if children is not None else [parent])
        return result
