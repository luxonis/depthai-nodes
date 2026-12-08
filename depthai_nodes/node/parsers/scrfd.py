from typing import Any, cast

import depthai as dai
import numpy as np

from depthai_nodes.message.creators import create_detection_message
from depthai_nodes.node.parsers.detection import DetectionParser
from depthai_nodes.node.parsers.utils.scrfd import (
    compute_anchor_centers,
    compute_scrfd_detections,
)


class SCRFDParser(DetectionParser):
    """Parser class for parsing the output of the SCRFD face detection model.

    Attributes:
        output_layer_name (``list[str]``): Names of the output layers relevant to the
            parser.
        conf_threshold (``float``): Confidence score threshold for detected faces.
        iou_threshold (``float``): Non-maximum suppression threshold.
        max_det (``int``): Maximum number of detections to keep.
        input_size (``tuple``): Input size of the model.
        feat_stride_fpn (``tuple``): Tuple of the feature strides.
        num_anchors (``int``): Number of anchors.

    Note:
        Emits ``dai.ImgDetections`` messages. dai.ImgDetections message containing
        bounding boxes, labels, and confidence scores of detected faces.
    """

    def __init__(
        self,
        output_layer_names: list[str] | None = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        max_det: int = 100,
        input_size: tuple[int, int] = (640, 640),
        feat_stride_fpn: tuple = (8, 16, 32),
        num_anchors: int = 2,
    ) -> None:
        """Initializes the parser node.

        Args:
            output_layer_names: Names of the output layers relevant to the parser.
            conf_threshold: Confidence score threshold for detected faces.
            iou_threshold: Non-maximum suppression threshold.
            max_det: Maximum number of detections to keep.
            input_size: Input size of the model.
            feat_stride_fpn: List of the feature strides.
            num_anchors: Number of anchors.
        """
        super().__init__(conf_threshold, iou_threshold, max_det)
        self.output_layer_names = (
            [] if output_layer_names is None else output_layer_names
        )

        self.feat_stride_fpn = feat_stride_fpn
        self.num_anchors = num_anchors
        self.input_size = input_size
        self.label_names = ["Face"]
        self._refresh_cached_anchors()
        self._logger.debug(
            f"SCRFDParser initialized with output_layer_names={output_layer_names}, conf_threshold={conf_threshold}, iou_threshold={iou_threshold}, max_det={max_det}, input_size={input_size}, feat_stride_fpn={feat_stride_fpn}, num_anchors={num_anchors}"
        )

    def _refresh_cached_anchors(self) -> None:
        self._cached_anchors = compute_anchor_centers(
            self.feat_stride_fpn, self.input_size, self.num_anchors
        )

    def setOutputLayerNames(self, output_layer_names: list[str]) -> None:
        """Sets the output layer name(s) for the parser.

        Args:
            output_layer_names: The name of the output layer(s) to be used.
        """
        if not isinstance(output_layer_names, list):
            raise ValueError("Output layer names must be a list.")
        if not all(isinstance(layer, str) for layer in output_layer_names):
            raise ValueError("Output layer names must be a list of strings.")
        self.output_layer_names = output_layer_names
        self._logger.debug(f"Output layer names set to {self.output_layer_names}")

    def setInputSize(self, input_size: tuple[int, int]) -> None:
        """Sets the input size of the model.

        Args:
            input_size: Input size of the model.
        """
        if not isinstance(input_size, tuple):
            raise ValueError("Input size must be a tuple.")
        if not all(isinstance(size, int) for size in input_size):
            raise ValueError("Input size must be a tuple of integers.")
        self.input_size = input_size
        self._refresh_cached_anchors()
        self._logger.debug(f"Input size set to {self.input_size}")

    def setFeatStrideFPN(self, feat_stride_fpn: list[int]) -> None:
        """Sets the feature stride of the FPN.

        Args:
            feat_stride_fpn: Feature stride of the FPN.
        """
        if not isinstance(feat_stride_fpn, list):
            raise ValueError("Feature stride must be a list.")
        if not all(isinstance(stride, int) for stride in feat_stride_fpn):
            raise ValueError("Feature stride must be a list of integers.")
        self.feat_stride_fpn = feat_stride_fpn
        self._refresh_cached_anchors()
        self._logger.debug(f"Feature stride set to {self.feat_stride_fpn}")

    def setNumAnchors(self, num_anchors: int) -> None:
        """Sets the number of anchors.

        Args:
            num_anchors: Number of anchors.
        """
        if not isinstance(num_anchors, int):
            raise ValueError("Number of anchors must be an integer.")
        self.num_anchors = num_anchors
        self._refresh_cached_anchors()
        self._logger.debug(f"Number of anchors set to {self.num_anchors}")

    def build(
        self,
        head_config: dict[str, Any],
    ) -> "SCRFDParser":
        """Configures the parser.

        Args:
            head_config: The head configuration for the parser.

        Returns:
            The parser object with the head configuration set.
        """

        super().build(head_config)

        output_layers = head_config.get("outputs", [])
        score_layer_names = [layer for layer in output_layers if "score" in layer]
        bbox_layer_names = [layer for layer in output_layers if "bbox" in layer]
        kps_layer_names = [layer for layer in output_layers if "kps" in layer]

        if len(score_layer_names) != len(bbox_layer_names) or len(
            score_layer_names
        ) != len(kps_layer_names):
            raise ValueError(
                f"Number of score, bbox, and kps layers should be equal, got {len(score_layer_names)}, {len(bbox_layer_names)}, and {len(kps_layer_names)} layers."
            )

        self.output_layer_names = output_layers
        self.feat_stride_fpn = head_config.get("feat_stride_fpn", self.feat_stride_fpn)
        self.num_anchors = head_config.get("num_anchors", self.num_anchors)
        self._refresh_cached_anchors()

        self._logger.debug(
            f"SCRFDParser built with output_layer_names={self.output_layer_names}, feat_stride_fpn={self.feat_stride_fpn}, num_anchors={self.num_anchors}"
        )

        return self

    def run(self):
        """Read queued network outputs, parse them, and emit results while running.

        The pipeline invokes this processing loop. It exits when the input queue closes
        or the node stops.
        """
        self._logger.debug("SCRFDParser run started")
        while self.isRunning():
            try:
                output: dai.NNData = cast(dai.NNData, self.input.get())
            except dai.MessageQueue.QueueException:  # pyright: ignore[reportGeneralTypeIssues]  # SDK stub omits Exception base.
                break  # Pipeline was stopped

            (
                bboxes_concatenated,
                scores_concatenated,
                kps_concatenated,
            ) = self.extract(output)
            bboxes, scores, keypoints, labels, label_names = self.compute(
                bboxes_concatenated=bboxes_concatenated,
                scores_concatenated=scores_concatenated,
                kps_concatenated=kps_concatenated,
                feat_stride_fpn=self.feat_stride_fpn,
                input_size=self.input_size,
                num_anchors=self.num_anchors,
                score_threshold=self.conf_threshold,
                nms_threshold=self.iou_threshold,
                anchors=self._cached_anchors,
                label_names=self.label_names,
            )
            self.emit(output, bboxes, scores, keypoints, labels, label_names)

    def extract(
        self, output: dai.NNData
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Select and dequantize the model tensors needed for parsing.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.

        Returns:
            Lists of box, score, and keypoint tensors in configured stride order, shaped
            ``(N, 4)``, ``(N,)``, and ``(N, 10)`` per stride.

        Raises:
            ValueError: If a configured stride has no score, box, or keypoint layer.
        """
        scores_concatenated = []
        bboxes_concatenated = []
        kps_concatenated = []

        if len(self.output_layer_names) == 0:
            self.output_layer_names = output.getAllLayerNames()

        self._logger.debug(f"Processing input with layers: {output.getAllLayerNames()}")

        for stride in self.feat_stride_fpn:
            score_layer_name = f"score_{stride}"
            bbox_layer_name = f"bbox_{stride}"
            kps_layer_name = f"kps_{stride}"
            if score_layer_name not in self.output_layer_names:
                raise ValueError(
                    f"Layer {score_layer_name} not found in the model output."
                )
            if bbox_layer_name not in self.output_layer_names:
                raise ValueError(
                    f"Layer {bbox_layer_name} not found in the model output."
                )
            if kps_layer_name not in self.output_layer_names:
                raise ValueError(
                    f"Layer {kps_layer_name} not found in the model output."
                )

            score_tensor = (
                cast(np.ndarray, output.getTensor(score_layer_name, dequantize=True))
                .flatten()
                .astype(np.float32)
            )
            bbox_tensor = (
                cast(np.ndarray, output.getTensor(bbox_layer_name, dequantize=True))
                .reshape(len(score_tensor), 4)
                .astype(np.float32)
            )
            kps_tensor = (
                cast(np.ndarray, output.getTensor(kps_layer_name, dequantize=True))
                .reshape(len(score_tensor), 10)
                .astype(np.float32)
            )

            scores_concatenated.append(score_tensor)
            bboxes_concatenated.append(bbox_tensor)
            kps_concatenated.append(kps_tensor)

        return bboxes_concatenated, scores_concatenated, kps_concatenated

    @staticmethod
    def compute(**kwargs):
        """Decode SCRFD arrays without sending a message.

        Args:
            **kwargs: Keyword arguments accepted by
                `depthai_nodes.node.parsers.utils.scrfd.compute_scrfd_detections`.

        Returns:
            Normalized center-XY/width/height boxes, scores, keypoints, zero-valued face
            class IDs, and optional mapped class names.
        """
        return compute_scrfd_detections(**kwargs)

    def emit(
        self,
        output: dai.NNData,
        bboxes: np.ndarray,
        scores: np.ndarray,
        keypoints: np.ndarray,
        labels: np.ndarray,
        label_names: list[str] | None,
    ) -> None:
        """Create a ``dai.ImgDetections`` message and send it on ``out``.

        Copies source timestamps and sequence number, and carries the source image
        transformation when present.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.
            bboxes: Normalized center-XY/width/height boxes returned by ``compute()``.
            scores: Confidence scores corresponding to the computed payload.
            keypoints: Normalized keypoint coordinates returned by ``compute()``.
            labels: Integer class IDs corresponding to the boxes.
            label_names: Optional class names corresponding to the detections.
        """
        message = create_detection_message(
            bboxes=bboxes,
            scores=scores,
            labels=labels,
            label_names=label_names,
            keypoints=keypoints,
        )
        message.setTimestamp(output.getTimestamp())
        message.setSequenceNum(output.getSequenceNum())
        message.setTimestampDevice(output.getTimestampDevice())
        transformation = output.getTransformation()
        if transformation is not None:
            message.setTransformation(transformation)

        self._logger.debug(f"Created detection message with {len(bboxes)} detections")
        self.out.send(message)
        self._logger.debug("Detection message sent successfully")
