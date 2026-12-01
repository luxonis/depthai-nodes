"""Native parser messages and custom messages for DepthAI v3.

Parser creators return native DepthAI messages. The package requires DepthAI
3.12.0. Use `depthai_nodes.message.creators` to construct messages from
arrays and `depthai_nodes.message.utils` for copying and detection geometry.

.. contents:: Contents
   :depth: 2

Native parser messages
======================

The creator functions document the required shapes, coordinate conventions,
and value ranges for each payload:

* ``dai.ImgDetections`` contains detections, including optional keypoints and
  instance masks; ``dai.SpatialImgDetections`` adds spatial coordinates.
* ``dai.SegmentationMask`` contains a segmentation mask.
* ``dai.beta.Classifications`` contains class names and scores, including
  sequence classification results.
* ``dai.beta.Clusters`` and ``dai.beta.Cluster`` represent grouped 2D points.
* ``dai.beta.Keypoints`` contains keypoints and optional skeleton edges.
* ``dai.beta.Lines`` and ``dai.beta.Line`` represent line detections.
* ``dai.beta.Map2D`` stores a numeric map, such as a depth estimate.
* ``dai.beta.Predictions`` and ``dai.beta.Prediction`` store regression results.
* ``dai.TrackedFeatures`` represents feature points and matches.
* ``dai.ImgFrame`` and ``dai.NNData`` carry images and embedding tensors.

Custom messages
===============

`AxialDepthFrameResult` associates native target-axial depth with correction
provenance inside one Python runtime, including standalone OAK-4 apps.


`Collection` stores items of one runtime type. Add items with ``append()``
or ``extend()``. The first item establishes the accepted type; an initially
empty collection infers its type when populated. Assigning ``items`` validates
the replacement list, but directly mutating the returned list bypasses that
validation. ``copy()`` copies each item through ``copy_message`` and preserves
the message timestamps and sequence number.

`GatheredData` extends `Collection` with a reference message. Assigning
``reference_data`` copies its timestamps and sequence number to the message.
`depthai_nodes.node.GatherData` produces these messages by matching messages
around a reference timestamp.

`SnapData` stores a snap name, a ``dai.FileGroup`` containing the image and
associated files, optional tags, and string metadata. Pass these messages to
`depthai_nodes.node.SnapsUploader` to upload them through the Hub Events API.

Example:
    Group detections with the frame they refer to::

        import depthai as dai
        from depthai_nodes.message import GatheredData

        frame = dai.ImgFrame()
        detections = dai.ImgDetections()
        batch = GatheredData(reference_data=frame, items=[detections])
        assert batch.reference_data is frame

Note:
    Creator functions populate payloads. Callers that emit messages from a
    pipeline must also set the appropriate timestamps, sequence number, and
    image transformation. Native message copies may share pixel storage; see
    `depthai_nodes.message.utils.copy_message` before modifying copied buffers.

Support plane
-------------

`SupportPlane` is the support plane equation ``normal · point + offset_mm = 0``
in millimeters, normalized on construction. ``toJson()``, ``fromJson()``,
``toJsonFile()``, and ``fromJsonFile()`` save and load exactly its ``normal`` and
``offset_mm``.

`depthai_nodes.node.SupportPlaneCalibrator` exchanges these messages:

* `SupportPlaneCalibrationControl` starts, stops, or resets calibration, or
  asks for a plane verification of a given support plane.
* `SupportPlaneCalibrationResult` ends a calibration attempt with a
  `CalibrationOutcome` and, only when it succeeded, its support plane
  candidates.
* `SupportPlaneCandidate` holds a ``plane`` with its ``inlier_count`` and
  ``inlier_ratio``.
* `SupportPlaneVerificationResult` reports the result of a plane verification:
  the plane's angle to gravity, its on-plane ratio, the share of the checked
  point cloud's sampled points that lie on the plane (``None`` when not
  measured), and whether it was accepted: level, below the camera, and with
  enough of the point cloud on it. The on-plane ratio is not a candidate's
  inlier ratio.

`depthai_nodes.node.AutoSupportPlaneCalibration` sends an `AutoSupportPlaneResult` for each
finished cycle: ``passed`` tells whether it found or confirmed a support plane,
and ``plane`` is the support plane in use, or ``None`` when there is none. It
is a Python ``Buffer`` subclass, so it travels between host nodes only; over
XLink or a ``RemoteConnection`` it arrives as a bare ``Buffer``.

The fields of these messages are read-only. `SupportPlane` and
`SupportPlaneCandidate` are frozen dataclasses that take keyword arguments and
raise ``TypeError`` for a wrong type or ``ValueError`` for an invalid value.

`depthai_nodes.node.SupportPlaneCalibration` publishes a
`SupportPlaneCandidateBatch` with zero or more `PlaneAssessment` values per
fit. A `SupportPlaneVerificationRequest` produces a
`SupportPlaneVerificationResult` with one assessment and the echoed request
ID. Both outputs preserve the cloud metadata and record the gravity direction
and IMU timestamps separately.

Box measurement
---------------

`BoxDetections` is a `Collection` of `BoxDetection` items, one box detection
per tracked box: its track ID, normalized bounding box, confidence, and tracking
status. A shared ``uint8`` segmentation mask covers the whole frame; a pixel
holds the index of the item it belongs to, and 255 marks background.
``getMask()`` returns one item's boolean mask.

`BoxMeasurements` is a `Collection` of `BoxMeasurementResult` items. Each result
repeats the box detection fields and adds a `MeasurementStatus` and, when the
box has any, its `BoxDimensions`: length, width, and height in millimeters. A
measured result always has dimensions. Both messages draw labelled box outlines
through ``getVisualizationMessage()``. `BoxDetection`, `BoxMeasurementResult`,
and `BoxDimensions` are frozen dataclasses that take keyword arguments and
raise the same errors as the support plane value types.

Boxes are measured against a support plane; see "Support plane" above.

MeasureAnything measurement
---------------------------

``MeasureAnythingDetectorConfig`` holds the existing `SupportPlane` value for runtime
updates through the detector's ``inputConfig``. An initial support plane can be
passed to ``build``. Without one, scene groups are consumed without processing
or output until a config supplies the plane. One queued update is applied before each scene,
when available. Its state persists and its plane snapshot travels through measurement.
Camera intrinsics, distortion, poses, and the reference-frame label come from
native image and point-cloud transformation metadata.

``MeasureAnythingDetections`` holds a tuple of eligible ``MeasureAnythingDetection`` objects. Each retains a
read-only float32 ``xyz_mm`` array in source-point order. ``candidate_id`` is a
zero-based proposal index local to the frame. ``decisions`` preserves all proposal
eligibility decisions without retaining the source cloud. Decision and source-timing
records are internal output details rather than public constructors. ``MeasureAnythingMeasurements``
holds one ``MeasureAnythingMeasurement`` per detected object. Its ``MeasureAnythingMeasurement.Status``
distinguishes no fit, a footprint with unknown height, and a measured cuboid.
``MeasureAnythingCuboid`` carries the base center, length axis, length, width, and optional
height. These messages preserve the frame's upward plane, complete algorithm ID,
all available source timing, and ``MeasureAnythingDetections.Outcome``. The same outcome
enum is available through ``MeasureAnythingMeasurements.Outcome``. Successful empty frames
and failed frames are distinct.

MeasureAnything messages retain nested Python values on one host. They have no XLink or
RemoteConnection serialization.
"""

from .auto_support_plane_config import AutoSupportPlaneConfig
from .auto_support_plane_result import AutoSupportPlaneResult
from .axial_depth import AxialDepthFrameResult
from .box_detections import BoxDetection, BoxDetections
from .box_measurements import (
    BoxDimensions,
    BoxMeasurementResult,
    BoxMeasurements,
    MeasurementStatus,
)
from .camera_movement import (
    CameraMovementCalibrationState,
    CameraMovementControl,
    CameraMovementEvent,
    CameraMovementReason,
    CameraMovementStatus,
)
from .collection import Collection
from .gathered_data import GatheredData
from .measure_anything import (
    MeasureAnythingCuboid,
    MeasureAnythingDetection,
    MeasureAnythingDetections,
    MeasureAnythingDetectorConfig,
    MeasureAnythingMeasurement,
    MeasureAnythingMeasurements,
)
from .snap_data import SnapData
from .support_plane import SupportPlane, SupportPlaneCandidate
from .support_plane_calibration import (
    CalibrationOutcome,
    PlaneAssessment,
    PlaneAssessmentReason,
    SupportPlaneCalibrationConfigMessage,
    SupportPlaneCalibrationControl,
    SupportPlaneCalibrationResult,
    SupportPlaneCandidateBatch,
    SupportPlaneVerificationRequest,
    SupportPlaneVerificationResult,
)

__all__ = [
    "AxialDepthFrameResult",
    "MeasureAnythingDetection",
    "MeasureAnythingCuboid",
    "MeasureAnythingDetectorConfig",
    "MeasureAnythingDetections",
    "MeasureAnythingMeasurement",
    "MeasureAnythingMeasurements",
    "GatheredData",
    "SnapData",
    "Collection",
    "BoxDetections",
    "BoxDetection",
    "BoxMeasurements",
    "BoxMeasurementResult",
    "BoxDimensions",
    "MeasurementStatus",
    "CameraMovementCalibrationState",
    "CameraMovementControl",
    "CameraMovementEvent",
    "CameraMovementReason",
    "CameraMovementStatus",
    "SupportPlane",
    "SupportPlaneCandidate",
    "SupportPlaneCalibrationControl",
    "SupportPlaneCalibrationConfigMessage",
    "SupportPlaneCalibrationResult",
    "SupportPlaneVerificationResult",
    "AutoSupportPlaneConfig",
    "AutoSupportPlaneResult",
    "CalibrationOutcome",
    "PlaneAssessment",
    "PlaneAssessmentReason",
    "SupportPlaneCandidateBatch",
    "SupportPlaneVerificationRequest",
]
