"""Observed support-plane evidence for ambiguous supplemental proposals."""

from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from .geometry import _cluster_voxels, _voxel_centroids


class PlaneWitness:
    """Detect a competing plane explanation, without imposing an object height.

    It checks finite observed XY projections and their mean, not a continuous footprint.
    Open or elevated supported objects are protected when observed 3D geometry connects
    the candidate to the supplied plane. Missing/noisy support geometry remains an
    ambiguity, never a dimension correction.
    """

    def __init__(
        self,
        scene,
        *,
        plane_band_mm=3.0,
        voxel_size_mm=2.0,
        horizontal_radius_mm=4.0,
        support_voxel_size_mm=6.0,
        support_radius_mm=11.0,
        support_contact_band_mm=12.0,
    ):
        if any(
            not np.isfinite(v) or v <= 0
            for v in [
                plane_band_mm,
                voxel_size_mm,
                horizontal_radius_mm,
                support_voxel_size_mm,
                support_radius_mm,
                support_contact_band_mm,
            ]
        ):
            raise ValueError("Plane-witness distances must be positive and finite")
        self.scene = scene
        self.plane_band = plane_band_mm
        self.support_voxel = support_voxel_size_mm
        self.support_radius = support_radius_mm
        self.support_contact_band = support_contact_band_mm
        self.support_model = None
        normal = np.asarray(scene.plane.normal)
        tangent = np.eye(3)[np.argmin(np.abs(normal))]
        tangent -= (tangent @ normal) * normal
        tangent /= np.linalg.norm(tangent)
        self.axes = np.stack((tangent, np.cross(normal, tangent)))
        self.radius = horizontal_radius_mm
        xyz = scene.cloud.xyz_mm
        heights = xyz @ normal + scene.plane.offset_mm
        points = xyz[np.abs(heights) <= plane_band_mm]
        self.tree = None
        if len(points) >= 100:
            xy = points @ self.axes.T
            centroids, _ = _voxel_centroids(
                np.column_stack((xy, np.zeros(len(xy)))), voxel_size_mm
            )
            self.tree = cKDTree(centroids[:, :2])

    def _has_observed_support(self, points):
        if self.support_model is None:
            scene = self.scene
            xyz = scene.cloud.xyz_mm
            heights = xyz @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
            foreground = xyz[heights > self.plane_band]
            if not len(foreground):
                self.support_model = (None, None, None)
            else:
                centroids, _ = _voxel_centroids(foreground, self.support_voxel)
                count, labels = _cluster_voxels(
                    centroids, self.support_radius, self.support_voxel
                )
                low = (
                    centroids @ np.asarray(scene.plane.normal) + scene.plane.offset_mm
                    <= self.support_contact_band
                )
                grounded = np.bincount(labels[low], minlength=count) != 0
                self.support_model = (cKDTree(centroids), labels, grounded)
        tree, labels, grounded = self.support_model
        if tree is None:
            return False
        for start in range(0, len(points), 4096):
            distance, nearest = tree.query(points[start : start + 4096], k=1)
            if np.any(
                (distance <= self.support_radius)
                & cast(np.ndarray, grounded)[cast(np.ndarray, labels)[nearest]]
            ):
                return True
        return False

    def has_competing_plane_evidence(self, points):
        if self.tree is None or len(points) < 3:
            return False
        xy = points @ self.axes.T
        # The mean helps probe the interior of a simple footprint, but can lie
        # outside a nonconvex object. It is not a continuous-footprint test.
        probes = np.vstack((xy.mean(axis=0), xy))
        for start in range(0, len(probes), 4096):
            distance = self.tree.query(probes[start : start + 4096], k=1)[0]
            if np.any(distance > self.radius):
                return False
        return not self._has_observed_support(points)
