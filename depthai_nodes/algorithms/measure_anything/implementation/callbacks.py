"""Internal computation types shared by the bundled modules."""

import hashlib
from dataclasses import dataclass

from .components import Components as NodeComponents
from .scene import (
    CameraView,
    CandidateDecision,
    CandidateResult,
    Cuboid,
    PointCloud,
    Scene,
    Segment,
    SupportPlane,
    project_points,
)

__all__ = [
    "CameraView",
    "CandidateDecision",
    "CandidateResult",
    "Components",
    "Cuboid",
    "PointCloud",
    "Scene",
    "Segment",
    "SupportPlane",
    "project_points",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Components(NodeComponents):
    """Only the original internal factory forwards an unused estimator."""

    estimate_plane: None = None
