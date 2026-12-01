"""Pipeline nodes for inference, postprocessing, and host-side message handling.

Create nodes with ``pipeline.create(...)`` and connect their input and output
ports. The classes in this package integrate native DepthAI inference and
parsers with Python postprocessing, image utilities, and custom message handling.

`ImageAlignDepthCorrection` converts ImageAlign source axial millimeters into
RGB target-camera axial depth before PointCloud, with explicit policy and
associated provenance. See `depthai_nodes.utils.axial_depth`.

.. contents:: Contents
   :depth: 2

Inference and parser selection
==============================

`ParsingNeuralNetwork` builds a neural network and the native DepthAI parsers
specified by an NN Archive. It exposes parser output through ``out`` and
``getOutput()`` and the underlying network's passthrough streams.
`HostParsingNeuralNetwork` offers the same interface with the Python parser
implementations from this package. `ExtendedNeuralNetwork` adds input resizing
and optional coordinate remapping around ``ParsingNeuralNetwork``.

`ParserGenerator` creates parsers from NN Archive head metadata. Its
``hostOnly=False`` default selects native DepthAI parsers; ``hostOnly=True``
selects this package's implementations. This flag selects the implementation,
not the device on which it executes. Native parser placement also depends on
DepthAI and the device platform. On RVC2, this package reports that
non-detection native parsers and detection parsers with mask outputs run on
the host. Most native parsers are in ``dai.beta.node``; detection and
segmentation parsers are in ``dai.node``.

``ParsingNeuralNetwork`` accepts an archive object, a Model Zoo reference, or a
``dai.NNModelDescription`` through ``nnSource``. For a local archive, construct
``dai.NNArchive(path)`` first. ``ExtendedNeuralNetwork`` accepts the same source
forms through ``nnSource``. See `ParsingNeuralNetwork.build` and
`ExtendedNeuralNetwork.build` for accepted inputs and configuration.

Example:
    Build native segmentation inference from a Model Zoo reference::

        import depthai as dai
        from depthai_nodes.node import ParsingNeuralNetwork

        with dai.Pipeline() as pipeline:
            camera = pipeline.create(dai.node.Camera).build()
            nn = pipeline.create(ParsingNeuralNetwork).build(
                camera,
                nnSource="luxonis/mediapipe-selfie-segmentation:256x144",
            )
            results = nn.out.createOutputQueue()
            pipeline.start()
            mask = results.get()

    Replace ``ParsingNeuralNetwork`` with ``HostParsingNeuralNetwork`` to
    select the host parser implementation.

Host parser catalogue
=====================

Host parsers consume ``dai.NNData`` and emit native DepthAI messages. Model
metadata must match the parser's expected tensor names and shapes. All parsers
in this catalogue can be imported from either ``depthai_nodes.node`` or
``depthai_nodes.node.parsers``.

Object detection
----------------

* `DetectionParser`: generic bounding-box and score tensors.
* `YOLOExtendedParser`: supported YOLO detection, pose, and instance
  segmentation variants.
* `YuNetParser` and `SCRFDParser`: face detection.
* `MPPalmDetectionParser`: MediaPipe palm detection.
* `PPTextDetectionParser`: PaddleOCR text detection.
* `RFDETRParser`: RF-DETR detections and optional
  instance masks.

These parsers emit ``dai.ImgDetections`` with the fields supported by the model.

Classification and segmentation
-------------------------------

* `ClassificationParser`: class names and scores in ``dai.beta.Classifications``.
* `ClassificationSequenceParser`: per-step classifications, including text
  recognition, in ``dai.beta.Classifications``.
* `SegmentationParser`: semantic masks in ``dai.SegmentationMask``.
* `FastSAMParser`: prompted segmentation in ``dai.SegmentationMask``.

Keypoints and feature matching
------------------------------

* `KeypointParser`: 2D or 3D keypoint tensors.
* `HRNetParser`: body keypoints from heatmaps.
* `SuperAnimalParser`: animal landmarks from heatmaps.

These keypoint parsers emit ``dai.beta.Keypoints``. `XFeatMonoParser` emits
``dai.TrackedFeatures`` from one source; `XFeatStereoParser` matches features
between two sources and emits paired ``dai.TrackedFeatures``.

Other outputs
-------------

* `LaneDetectionParser`: UFLD lane points in ``dai.beta.Clusters``.
* `MLSDParser`: line detections in ``dai.beta.Lines``.
* `EmbeddingsParser`: passes through ``dai.NNData`` embedding outputs.
* `RegressionParser`: regression values in ``dai.beta.Predictions``.
* `MapOutputParser`: numeric maps, including depth estimates, in ``dai.beta.Map2D``.
* `ImageOutputParser`: image-to-image results in ``dai.ImgFrame``.

Utility nodes
=============

Image and depth processing
--------------------------

* `ApplyColormap`: colorizes 2D maps and masks into ``dai.ImgFrame`` messages.
* `ApplyDepthColormap`: uses percentile normalization for depth or disparity;
  non-positive values are excluded from normalization and displayed as black.
* `FrameCropper`: crops and resizes frames using detections or groups of
  ``dai.ImageManipConfig`` messages, emitting one frame per crop.
* `Tiling`: produces tiled ``dai.ImageManipConfig`` groups and accepts runtime
  configuration changes.
* `ImgFrameOverlay`: blends two ``dai.ImgFrame`` streams.

Detection processing
--------------------

* `CoordinatesMapper`: maps supported messages from crops or tiles into a
  target image transformation, including map and mask pixels.
* `ImgDetectionsFilter`: filters native detections by label, confidence, or
  area, with optional suppression, sorting, and count limits.
* `InstanceToSemanticMask`: replaces instance IDs with detection class labels.

Example:
    With an existing pipeline and detection-producing ``nn.out`` stream::

        from depthai_nodes.node import ImgDetectionsFilter

        filtered = pipeline.create(ImgDetectionsFilter).build(nn.out)
        filtered.keepLabels([0]).minConfidence(0.5).sortByConfidence().takeFirstK(10)

    This keeps class 0 detections, orders them by descending confidence, and
    retains at most ten. ``rejectLabels([0])`` excludes class 0 instead.

Message handling and uploads
----------------------------

* `GatherData`: collects a configurable number of timestamp-matched messages
  per reference into `depthai_nodes.message.GatheredData`. The default count
  is the number of detections in the reference message. Emits groups in order with
  at most 32 pending references by default, and supports optional timeouts.
* `MessageCollector`: batches messages within half a frame interval into
  `depthai_nodes.message.Collection`, emitting when a newer timestamp falls outside the
  matching window.
* `SnapsUploader`: accepts `depthai_nodes.message.SnapData` and delegates uploads
  and optional offline caching to the native EventsManager.

Support plane
=============

`SupportPlaneCalibration` searches for planes and verifies equations for fixed
installations. `SupportPlaneCalibrationConfig` sets fit timing and shared
acceptance criteria. Use `depthai_nodes.SupportPlaneStore` to save and restore
application approvals.

`SupportPlaneCalibrator` finds the support plane in a point cloud, checked
against gravity from IMU data. Each Start control begins a calibration attempt,
which ends with one `depthai_nodes.message.SupportPlaneCalibrationResult` on
``out``; a succeeded result holds support plane candidates. A verify control
asks for a plane verification of a given support plane, answered with a
`depthai_nodes.message.SupportPlaneVerificationResult` on
``verificationOutput``. It carries the plane's angle to gravity, its on-plane
ratio (the share of the next point cloud on the plane within
``check_distance_mm``), and whether it was accepted: within
``max_gravity_angle_deg`` of level, below the camera within any range set by
``min_camera_height_mm`` and ``max_camera_height_mm``, and with an on-plane
ratio of at least ``min_on_plane_ratio``. Candidates pass the same level test
and hold at least ``min_inlier_count`` points and ``min_inlier_ratio`` of the
cloud. `PlaneCalibrationConfig` holds the plane-fitting and attempt settings,
fixed at ``build``.

``SupportPlaneCalibrator`` needs open3d, installed with
``pip install "depthai-nodes[box-measurement]"``; without it ``build`` raises
``ImportError``.

Example:
    With existing ``pointCloud`` and ``imu`` outputs and a point cloud of
    ``width`` by ``height`` points, calibrate once and save the best support
    plane::

        from depthai_nodes.message import SupportPlaneCalibrationControl
        from depthai_nodes.node import SupportPlaneCalibrator

        calibrator = pipeline.create(SupportPlaneCalibrator).build(
            pointCloud, imu, (width, height)
        )
        control = calibrator.inputControl.createInputQueue()
        results = calibrator.out.createOutputQueue()
        pipeline.start()

        control.send(SupportPlaneCalibrationControl.start())
        result = results.get()
        if result.candidates:
            best = max(result.candidates, key=lambda c: c.inlier_count)
            best.plane.toJsonFile("support_plane.json")

    ``result.outcome`` tells whether the attempt succeeded, failed at the
    attempt cap, or was cancelled; only a succeeded result has candidates.

`AutoSupportPlaneCalibration` uses `SupportPlaneCalibration` to find and hold a support
plane. It ranks passing assessments by sampled on-plane point count and breaks
ties by perpendicular distance. It emits an
`depthai_nodes.message.AutoSupportPlaneResult` on ``out`` when it finds or
confirms a plane. Read ``candidatesOutput`` for every fit batch and
``verificationOutput`` for assessments from the startup gate and periodic
checks.

``ON_START`` holds the first passing plane. ``CONTINUOUS`` checks the held
plane at ``check_interval_sec`` and starts a refit after repeated failed checks.
The held plane stays in use while the refit searches for a passing replacement.
A supplied ``initialPlane`` is assessed before use. Use
`SupportPlaneCalibration` directly for human approval.

Set ``vertical_distance_range_mm``, ``min_on_plane_ratio``,
``min_sampled_point_count``, ``check_distance_mm``, or ``max_gravity_angle_deg``
directly on `depthai_nodes.message.AutoSupportPlaneConfig` to override the
corresponding acceptance limits. Send a complete config to ``inputConfig`` to
replace the settings at runtime. If the limits change, ``out`` emits a failed
result with no plane while the node verifies the old plane under the new limits.

Existing callers can pass a `PlaneCalibrationConfig` to select the legacy
calibrator, which supports the ``selectCandidate`` callback and attempt cap.
A callback supplied without a config also uses the legacy calibrator.

Example:
    With existing ``pointCloud`` and ``imu`` outputs and a point cloud of
    ``width`` by ``height`` points::

        from dataclasses import replace

        from depthai_nodes.message import AutoSupportPlaneConfig
        from depthai_nodes.node import AutoSupportPlaneCalibration

        config = AutoSupportPlaneConfig(
            mode=AutoSupportPlaneConfig.Mode.CONTINUOUS,
            vertical_distance_range_mm=(700, 900),
        )
        node = pipeline.create(AutoSupportPlaneCalibration).build(
            pointCloud, imu, (width, height), config
        )
        results = node.out.createOutputQueue()
        checks = node.verificationOutput.createOutputQueue()
        configs = node.inputConfig.createInputQueue()
        pipeline.start()
        configs.send(replace(config, min_on_plane_ratio=0.25))


Box measurement
===============

* `BoxDetector`: detects, segments, and tracks boxes in a color stream and
  emits `depthai_nodes.message.BoxDetections`.
* `BoxDimensioner`: measures box detections in an organized point cloud and
  emits `depthai_nodes.message.BoxMeasurements`.
* `BoxMeasurer`: wires ``BoxDetector`` into ``BoxDimensioner`` behind one
  ``build``.

Boxes are measured against a support plane; see "Support plane" above. It
comes from the ``plane`` of a support plane candidate in a
`depthai_nodes.message.SupportPlaneCalibrationResult` or from a saved file
through ``SupportPlane.fromJsonFile``, and is passed to ``build`` or through
``setSupportPlane``. The confidence threshold and the support plane can both
change while the pipeline runs.

``BoxDetector`` and ``BoxMeasurer`` run on RVC4 only and download the
``luxonis/box-instance-segmentation`` model from the Model Zoo at build.
``BoxDimensioner`` and ``BoxMeasurer`` need open3d, installed with
``pip install "depthai-nodes[box-measurement]"``; without it their ``build``
raises ``ImportError``.

Example:
    With existing ``color`` and ``pointCloud`` outputs and a point cloud of
    ``width`` by ``height`` points::

        from depthai_nodes.message import SupportPlane
        from depthai_nodes.node import BoxMeasurer

        plane = SupportPlane.fromJsonFile("support_plane.json")
        measurer = pipeline.create(BoxMeasurer).build(
            color, pointCloud, (width, height), supportPlane=plane
        )
        measurements = measurer.out.createOutputQueue()

    Each ``BoxMeasurements`` message read from ``measurements`` holds one
    result per box detection, with its box dimensions once measured.

MeasureAnything measurement
===========================

`MeasureAnythingDetector` selects eligible object point clouds from calibrated
scene inputs. `MeasureAnythingDimensioner` fits their dimensions against the
plane carried by each detection batch. Install
``depthai-nodes[measure-anything]`` for the frozen algorithm's dependencies.

The node class docstrings describe wiring, input profiles, calibration,
synchronization, support-plane updates, outputs and current limitations.
The packaged ``algorithms/measure_anything/implementation/visualization.html``
provides the interactive algorithm and evidence guide. Existing box nodes retain
their separate APIs and behavior.

Extending the package
=====================

`BaseHostNode` supplies platform-specific image formats and logging for
synchronized ``process()`` callbacks. `BaseThreadedHostNode` provides the same
setup for nodes with their own ``run()`` loop. `BaseParser` defines the common
NNData input and parsed-message output interface.

Parser implementations separate tensor extraction, array computation, and
message emission. Document tensor layouts and coordinate conventions on the
processing helper and preserve input metadata when emitting results.
"""

from .apply_colormap import ApplyColormap
from .apply_depth_colormap import ApplyDepthColormap
from .base_host_node import BaseHostNode
from .base_threaded_host_node import BaseThreadedHostNode
from .box_detector import BoxDetector
from .box_dimensioner import BoxDimensioner
from .box_measurer import BoxMeasurer
from .camera_movement_detector import CameraMovementConfig, CameraMovementDetector
from .coordinates_mapper import CoordinatesMapper
from .extended_neural_network import ExtendedNeuralNetwork
from .frame_cropper import FrameCropper
from .gather_data import GatherData
from .host_parsing_neural_network import HostParsingNeuralNetwork
from .image_align_depth_correction import ImageAlignDepthCorrection
from .img_detections_filter import ImgDetectionsFilter
from .img_frame_overlay import ImgFrameOverlay
from .instance_to_semantic_mask import InstanceToSemanticMask
from .measure_anything_detector import MeasureAnythingDetector
from .measure_anything_dimensioner import MeasureAnythingDimensioner
from .message_collector import MessageCollector
from .parser_generator import ParserGenerator
from .parsers.base_parser import BaseParser
from .parsers.classification import ClassificationParser
from .parsers.classification_sequence import ClassificationSequenceParser
from .parsers.detection import DetectionParser
from .parsers.embeddings import EmbeddingsParser
from .parsers.fastsam import FastSAMParser
from .parsers.hrnet import HRNetParser
from .parsers.image_output import ImageOutputParser
from .parsers.keypoints import KeypointParser
from .parsers.lane_detection import LaneDetectionParser
from .parsers.map_output import MapOutputParser
from .parsers.mediapipe_palm_detection import MPPalmDetectionParser
from .parsers.mlsd import MLSDParser
from .parsers.ppdet import PPTextDetectionParser
from .parsers.regression import RegressionParser
from .parsers.rf_detr import RFDETRParser
from .parsers.scrfd import SCRFDParser
from .parsers.segmentation import SegmentationParser
from .parsers.superanimal_landmarker import SuperAnimalParser
from .parsers.xfeat import XFeatMonoParser, XFeatStereoParser
from .parsers.yolo import YOLOExtendedParser
from .parsers.yunet import YuNetParser
from .parsing_neural_network import ParsingNeuralNetwork
from .snaps_uploader import SnapsUploader
from .support_plane_calibrator import (
    AutoSupportPlaneCalibration,
    AutoSupportPlaneConfig,
    PlaneCalibrationConfig,
    SupportPlaneCalibration,
    SupportPlaneCalibrationConfig,
    SupportPlaneCalibrator,
)
from .tiling import Tiling

__all__ = [
    "ImageAlignDepthCorrection",
    "MeasureAnythingDetector",
    "MeasureAnythingDimensioner",
    "ApplyColormap",
    "ApplyDepthColormap",
    "CoordinatesMapper",
    "ExtendedNeuralNetwork",
    "Tiling",
    "ParserGenerator",
    "ParsingNeuralNetwork",
    "HostParsingNeuralNetwork",
    "ImageOutputParser",
    "YuNetParser",
    "KeypointParser",
    "HRNetParser",
    "SuperAnimalParser",
    "RFDETRParser",
    "MPPalmDetectionParser",
    "SCRFDParser",
    "SegmentationParser",
    "MLSDParser",
    "XFeatMonoParser",
    "XFeatStereoParser",
    "ClassificationParser",
    "YOLOExtendedParser",
    "FastSAMParser",
    "RegressionParser",
    "PPTextDetectionParser",
    "MapOutputParser",
    "ClassificationSequenceParser",
    "LaneDetectionParser",
    "BaseParser",
    "DetectionParser",
    "EmbeddingsParser",
    "GatherData",
    "ImgFrameOverlay",
    "ImgDetectionsFilter",
    "MessageCollector",
    "SnapsUploader",
    "BaseHostNode",
    "InstanceToSemanticMask",
    "FrameCropper",
    "BaseThreadedHostNode",
    "BoxDimensioner",
    "BoxDetector",
    "BoxMeasurer",
    "CameraMovementConfig",
    "CameraMovementDetector",
    "SupportPlaneCalibration",
    "SupportPlaneCalibrationConfig",
    "SupportPlaneCalibrator",
    "PlaneCalibrationConfig",
    "AutoSupportPlaneCalibration",
    "AutoSupportPlaneConfig",
]
