"""Conservative replacements supported by original observed geometry."""

from typing import cast

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..callbacks import PointCloud


def footprint(cuboid, plane):
    normal = np.asarray(plane.normal)
    u = np.eye(3)[np.argmin(np.abs(normal))]
    u -= (u @ normal) * normal
    u /= np.linalg.norm(u)
    axes = np.stack((u, np.cross(normal, u)))
    length = np.asarray(cuboid.length_axis) * cuboid.length_mm / 2
    width = np.cross(normal, cuboid.length_axis) * cuboid.width_mm / 2
    corners = [
        np.asarray(cuboid.base_center_mm) + sx * length + sy * width
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    return cast(np.ndarray, np.float32(np.asarray(corners) @ axes.T))


def observed_proposal(scene, candidate, measure, result_index, *, replaceable=False):
    """Describe a usable eligible observation without changing its point rows."""
    if candidate.decision != "eligible":
        return None
    rows = candidate.segment.point_indices
    cuboid = measure(
        PointCloud(scene.cloud.xyz_mm[rows], scene.cloud.frame), scene.plane
    )
    if cuboid is None:
        return None
    polygon = footprint(cuboid, scene.plane)
    return {
        "rows": rows,
        "polygon": polygon,
        "area": cv2.contourArea(polygon),
        "result_index": result_index,
        "replaceable": replaceable,
    }


def expansion_parent(
    scene,
    observation,
    retained,
    *,
    min_area_ratio=1.5,
    footprint_coverage_fraction=0.9,
    observed_coverage_fraction=0.9,
    association_radius_mm=30.0,
    min_new_geometry_fraction=0.2,
    max_other_overlap_fraction=0.1,
):
    """Find one coarse fragment covered by a larger validated observation.

    Significant overlap with any other retained usable observation vetoes the
    replacement. Both footprint containment and actual observed point coverage are
    required. No rejected proposal is promoted, no geometry is synthesized, and
    replacements cannot form an iterative growth chain.
    """
    if not np.isfinite(min_area_ratio) or min_area_ratio <= 1:
        raise ValueError("Expansion area ratio must be finite and greater than one")
    if not np.isfinite(association_radius_mm) or association_radius_mm <= 0:
        raise ValueError("Expansion association radius must be positive and finite")
    if (
        not all(
            0 < value <= 1
            for value in (
                footprint_coverage_fraction,
                observed_coverage_fraction,
                min_new_geometry_fraction,
            )
        )
        or not 0 <= max_other_overlap_fraction < 1
    ):
        raise ValueError("Invalid expansion coverage or overlap fraction")
    if observation is None or observation["area"] <= 0:
        return None
    related = []
    for old in retained:
        intersection, _ = cv2.intersectConvexConvex(
            observation["polygon"], old["polygon"]
        )
        if intersection > max_other_overlap_fraction * min(
            observation["area"], old["area"]
        ):
            related.append((old, intersection))
    if len(related) != 1:
        return None
    old, intersection = related[0]
    if (
        not old["replaceable"]
        or observation["area"] < min_area_ratio * old["area"]
        or intersection < footprint_coverage_fraction * old["area"]
    ):
        return None
    xyz = scene.cloud.xyz_mm
    points, parent = xyz[observation["rows"]], xyz[old["rows"]]
    if (
        np.mean(cKDTree(points).query(parent, k=1)[0] <= association_radius_mm)
        < observed_coverage_fraction
    ):
        return None
    sample = points[np.linspace(0, len(points) - 1, min(len(points), 4096), dtype=int)]
    if (
        np.mean(cKDTree(parent).query(sample, k=1)[0] > association_radius_mm)
        < min_new_geometry_fraction
    ):
        return None
    return old["result_index"]


def refine_accepted(
    scene,
    coarse,
    fine,
    measure,
    *,
    association_radius_mm=30.0,
    child_near_fraction=0.8,
    parent_coverage_fraction=0.8,
    max_child_footprint_overlap_fraction=0.1,
):
    """Replace a parent only with a nonoverlapping, observed covering partition.

    No fine proposal is added on its own. Original parents survive an ambiguous or
    incomplete partition. Visibility and measurement validity apply to every proposed
    child; geometry stays in original scene rows.
    """
    if not np.isfinite(association_radius_mm) or association_radius_mm <= 0:
        raise ValueError("association_radius_mm must be positive and finite")
    if not all(
        0 < value <= 1 for value in [child_near_fraction, parent_coverage_fraction]
    ):
        raise ValueError("Partition coverage fractions must be in (0,1]")
    if not 0 <= max_child_footprint_overlap_fraction < 1:
        raise ValueError("Invalid child footprint overlap fraction")
    xyz = scene.cloud.xyz_mm
    parents = []
    for i, candidate in enumerate(coarse):
        if candidate.decision != "eligible":
            continue
        points = xyz[candidate.segment.point_indices]
        cuboid = measure(PointCloud(points, scene.cloud.frame), scene.plane)
        if cuboid is not None:
            polygon = footprint(cuboid, scene.plane)
            parents.append(
                (i, points, cKDTree(points), polygon, cv2.contourArea(polygon))
            )
    trace = {
        "parents_considered": len(parents),
        "fine_candidates": 0,
        "fine_usable_eligible": 0,
        "parents_replaced": 0,
        "children_emitted": 0,
        "ambiguous_child_associations": 0,
        "other_parent_conflicts": 0,
    }
    if not parents:
        return coarse, trace
    proposals = fine.find_candidates(scene)
    trace["fine_candidates"] = len(proposals)
    children = []
    for i, candidate in enumerate(proposals):
        if candidate.decision != "eligible":
            continue
        points = xyz[candidate.segment.point_indices]
        cuboid = measure(PointCloud(points, scene.cloud.frame), scene.plane)
        if cuboid is None:
            continue
        sample = points[
            np.linspace(0, len(points) - 1, min(len(points), 4096), dtype=int)
        ]
        near = [
            parent_index
            for parent_index, _, tree, _, _ in parents
            if np.mean(tree.query(sample, k=1)[0] <= association_radius_mm)
            >= child_near_fraction
        ]
        if len(near) > 1:
            trace["ambiguous_child_associations"] += 1
        if len(near) == 1:
            polygon = footprint(cuboid, scene.plane)
            children.append(
                (i, candidate, near, cKDTree(points), polygon, cv2.contourArea(polygon))
            )
    trace["fine_usable_eligible"] = len(children)
    replacements, used = {}, set()
    for parent_index, points, _, _, _ in parents:
        group = [
            child
            for child in children
            if parent_index in child[2] and child[0] not in used
        ]
        if len(group) < 2:
            continue
        disjoint = True
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                intersection, _ = cv2.intersectConvexConvex(left[4], right[4])
                if intersection > max_child_footprint_overlap_fraction * min(
                    left[5], right[5]
                ):
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue
        for child in group:
            for other_index, _, _, polygon, area in parents:
                if other_index == parent_index:
                    continue
                intersection, _ = cv2.intersectConvexConvex(child[4], polygon)
                if intersection > max_child_footprint_overlap_fraction * min(
                    child[5], area
                ):
                    trace["other_parent_conflicts"] += 1
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue
        covered = np.zeros(len(points), dtype=bool)
        for child in group:
            covered |= child[3].query(points, k=1)[0] <= association_radius_mm
        if np.mean(covered) < parent_coverage_fraction:
            continue
        replacements[parent_index] = [child[1] for child in group]
        used.update(child[0] for child in group)
    result = []
    for i, candidate in enumerate(coarse):
        result.extend(replacements.get(i, [candidate]))
    trace.update(
        parents_replaced=len(replacements),
        children_emitted=sum(map(len, replacements.values())),
    )
    return result, trace
