from typing import Any, cast

import depthai as dai
import numpy as np

from depthai_nodes.message.creators import create_segmentation_message
from depthai_nodes.node.parsers.base_parser import BaseParser
from depthai_nodes.node.parsers.utils.fastsam import (
    compute_fastsam_mask,
)
from depthai_nodes.node.parsers.utils.masks_utils import get_segmentation_outputs


class FastSAMParser(BaseParser):
    """Parser class for parsing the output of the FastSAM model.

    Attributes:
        conf_threshold (``float``): Confidence score threshold for detected objects.
        n_classes (``int``): Number of classes in the model.
        iou_threshold (``float``): Non-maximum suppression threshold.
        mask_conf (``float``): Mask confidence threshold.
        prompt (``str``): Prompt type.
        points (``tuple[int, int]``): Points.
        point_label (``int``): Point label.
        bbox (``tuple[int, int, int, int]``): Bounding box.
        yolo_outputs (``list[str]``): Names of the YOLO outputs.
        mask_outputs (``list[str]``): Names of the mask outputs.
        protos_output (``str``): Name of the protos output.

    Note:
        Emits ``dai.SegmentationMask`` messages. dai.SegmentationMask message containing
        the resulting segmentation masks given the prompt.
    """

    def __init__(
        self,
        conf_threshold: float = 0.5,
        n_classes: int = 1,
        iou_threshold: float = 0.5,
        mask_conf: float = 0.5,
        prompt: str = "everything",
        points: tuple[int, int] | None = None,
        point_label: int | None = None,
        bbox: tuple[int, int, int, int] | None = None,
        yolo_outputs: list[str] | None = None,
        mask_outputs: list[str] | None = None,
        protos_output: str = "protos_output",
    ) -> None:
        """Initializes the parser node.

        Args:
            conf_threshold: The confidence threshold for the detections
            n_classes: The number of classes in the model
            iou_threshold: The intersection over union threshold
            mask_conf: The mask confidence threshold
            prompt: The prompt type
            points: The points
            point_label: The point label
            bbox: The bounding box
            yolo_outputs: The YOLO outputs
            mask_outputs: The mask outputs
            protos_output: The protos output
        """
        super().__init__()
        self.conf_threshold = conf_threshold
        self.n_classes = n_classes
        self.iou_threshold = iou_threshold
        self.mask_conf = mask_conf
        self.prompt = prompt
        self.points = points
        self.point_label = point_label
        self.bbox = bbox
        self.yolo_outputs = (
            ["output1_yolov8", "output2_yolov8", "output3_yolov8"]
            if yolo_outputs is None
            else yolo_outputs
        )
        self.mask_outputs = (
            ["output1_masks", "output2_masks", "output3_masks"]
            if mask_outputs is None
            else mask_outputs
        )
        self.protos_output = protos_output
        self._logger.debug(
            f"FastSAMParser initialized with conf_threshold={conf_threshold}, n_classes={n_classes}, iou_threshold={iou_threshold}, mask_conf={mask_conf}, prompt='{prompt}', points={points}, point_label={point_label}, bbox={bbox}, yolo_outputs={yolo_outputs}, mask_outputs={mask_outputs}, protos_output='{protos_output}'"
        )

    def setConfidenceThreshold(self, threshold: float) -> None:
        """Sets the confidence score threshold.

        Args:
            threshold: Confidence score threshold.
        """
        if not isinstance(threshold, float):
            raise ValueError("Confidence threshold must be a float.")
        if threshold < 0 or threshold > 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        self.conf_threshold = threshold
        self._logger.debug(f"Confidence threshold set to {self.conf_threshold}")

    def setNumClasses(self, n_classes: int) -> None:
        """Sets the number of classes in the model.

        Args:
            n_classes: The number of classes in the model.
        """
        if not isinstance(n_classes, int):
            raise ValueError("Number of classes must be an integer.")
        self.n_classes = n_classes
        self._logger.debug(f"Number of classes set to {self.n_classes}")

    def setIouThreshold(self, iou_threshold: float) -> None:
        """Sets the intersection over union threshold.

        Args:
            iou_threshold: The intersection over union threshold.
        """
        if not isinstance(iou_threshold, float):
            raise ValueError("IOU threshold must be a float.")
        if iou_threshold < 0 or iou_threshold > 1:
            raise ValueError("IOU threshold must be between 0 and 1.")
        self.iou_threshold = iou_threshold
        self._logger.debug(
            f"Intersection over union threshold set to {self.iou_threshold}"
        )

    def setMaskConfidence(self, mask_conf: float) -> None:
        """Sets the mask confidence threshold.

        Args:
            mask_conf: The mask confidence threshold.
        """
        if not isinstance(mask_conf, float):
            raise ValueError("Mask confidence must be a float.")
        if mask_conf < 0 or mask_conf > 1:
            raise ValueError("Mask confidence must be between 0 and 1.")
        self.mask_conf = mask_conf
        self._logger.debug(f"Mask confidence threshold set to {self.mask_conf}")

    def setPrompt(self, prompt: str) -> None:
        """Sets the prompt type.

        Args:
            prompt: The prompt type
        """
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")
        if prompt not in ["everything", "bbox", "point"]:
            raise ValueError("Prompt must be one of 'everything', 'bbox', or 'point'")
        self.prompt = prompt
        self._logger.debug(f"Prompt set to '{self.prompt}'")

    def setPoints(self, points: tuple[int, int]) -> None:
        """Sets the points.

        Args:
            points: The points
        """
        if not isinstance(points, tuple):
            raise ValueError("Points must be a tuple.")
        if len(points) != 2:
            raise ValueError("Points must be a tuple of length 2.")
        if not all(isinstance(p, int) for p in points):
            raise ValueError("Point elements must be integers.")
        self.points = points
        self._logger.debug(f"Points set to {self.points}")

    def setPointLabel(self, point_label: int) -> None:
        """Sets the point label.

        Args:
            point_label: The point label
        """
        if not isinstance(point_label, int):
            raise ValueError("Point label must be an integer.")
        self.point_label = point_label
        self._logger.debug(f"Point label set to {self.point_label}")

    def setBoundingBox(self, bbox: tuple[int, int, int, int]) -> None:
        """Sets the bounding box.

        Args:
            bbox: The bounding box
        """
        if not isinstance(bbox, tuple):
            raise ValueError("Bounding box must be a tuple.")
        if len(bbox) != 4:
            raise ValueError("Bounding box must be a tuple of length 4.")
        if not all(isinstance(b, int) for b in bbox):
            raise ValueError("Bounding box elements must be integers.")
        self.bbox = bbox
        self._logger.debug(f"Bounding box set to {self.bbox}")

    def setYoloOutputs(self, yolo_outputs: list[str]) -> None:
        """Sets the YOLO outputs.

        Args:
            yolo_outputs: The YOLO outputs
        """
        if not isinstance(yolo_outputs, list):
            raise ValueError("YOLO outputs must be a list.")
        if not all(isinstance(o, str) for o in yolo_outputs):
            raise ValueError("YOLO outputs must be a list of strings.")
        self.yolo_outputs = yolo_outputs
        self._logger.debug(f"YOLO outputs set to {self.yolo_outputs}")

    def setMaskOutputs(self, mask_outputs: list[str]) -> None:
        """Sets the mask outputs.

        Args:
            mask_outputs: The mask outputs
        """
        if not isinstance(mask_outputs, list):
            raise ValueError("Mask outputs must be a list.")
        if not all(isinstance(o, str) for o in mask_outputs):
            raise ValueError("Mask outputs must be a list of strings.")
        self.mask_outputs = mask_outputs
        self._logger.debug(f"Mask outputs set to {self.mask_outputs}")

    def setProtosOutput(self, protos_output: str) -> None:
        """Sets the protos output.

        Args:
            protos_output: The protos output
        """
        if not isinstance(protos_output, str):
            raise ValueError("Protos output must be a string.")
        self.protos_output = protos_output
        self._logger.debug(f"Protos output set to '{self.protos_output}'")

    def build(self, head_config: dict[str, Any]) -> "FastSAMParser":
        """Configures the parser.

        Args:
            head_config: The head configuration for the parser.

        Returns:
            The parser object with the head configuration set.
        """

        output_layers = head_config["outputs"]
        yolo_outputs = [name for name in output_layers if "_yolo" in name]
        if len(yolo_outputs) != 0:
            self.yolo_outputs = yolo_outputs

        mask_outputs = [name for name in output_layers if "_masks" in name]
        if len(mask_outputs) != 0:
            self.mask_outputs = mask_outputs

        self.protos_output = head_config.get("protos_output", self.protos_output)

        self.conf_threshold = head_config.get("conf_threshold", self.conf_threshold)
        self.n_classes = head_config.get("n_classes", self.n_classes)
        self.iou_threshold = head_config.get("iou_threshold", self.iou_threshold)
        self.mask_conf = head_config.get("mask_conf", self.mask_conf)
        self.prompt = head_config.get("prompt", self.prompt)
        self.points = head_config.get("points", self.points)
        self.point_label = head_config.get("point_label", self.point_label)
        self.bbox = head_config.get("bbox", self.bbox)

        self._logger.debug(
            f"FastSAMParser built with conf_threshold={self.conf_threshold}, n_classes={self.n_classes}, iou_threshold={self.iou_threshold}, mask_conf={self.mask_conf}, prompt='{self.prompt}', points={self.points}, point_label={self.point_label}, bbox={self.bbox}, yolo_outputs={self.yolo_outputs}, mask_outputs={self.mask_outputs}, protos_output='{self.protos_output}'"
        )

        return self

    def run(self):
        """Read queued network outputs, parse them, and emit results while running.

        The pipeline invokes this processing loop. It exits when the input queue closes
        or the node stops.
        """
        self._logger.debug("FastSAMParser run started")
        if self.prompt not in ["everything", "bbox", "point"]:
            raise ValueError("Prompt must be one of 'everything', 'bbox', or 'point'")

        while self.isRunning():
            try:
                output: dai.NNData = cast(dai.NNData, self.input.get())
            except dai.MessageQueue.QueueException:  # pyright: ignore[reportGeneralTypeIssues]  # SDK stub omits Exception base.
                break  # Pipeline was stopped, no more data

            (
                outputs_values,
                masks_outputs_values,
                protos_output,
                protos_len,
            ) = self.extract(output)
            results_masks, mask_count = self.compute(
                outputs_values,
                masks_outputs_values,
                protos_output,
                protos_len,
                conf_threshold=self.conf_threshold,
                n_classes=self.n_classes,
                iou_threshold=self.iou_threshold,
                mask_conf=self.mask_conf,
                prompt=self.prompt,
                points=self.points,
                point_label=self.point_label,
                bbox=self.bbox,
            )
            self.emit(output, results_masks, mask_count)

    def extract(
        self, output: dai.NNData
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, int]:
        """Select and dequantize the model tensors needed for parsing.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.

        Returns:
            Detection heads in lexical layer-name order, mask coefficient heads,
            prototype tensor, and prototype channel count; arrays are dequantized
            float32 in NCHW order.
        """
        outputs_names = sorted([name for name in self.yolo_outputs])
        self._logger.debug(f"Processing input with layers: {outputs_names}")
        outputs_values = [
            cast(
                np.ndarray,
                output.getTensor(
                    o, dequantize=True, storageOrder=dai.TensorInfo.StorageOrder.NCHW
                ),
            ).astype(np.float32)
            for o in outputs_names
        ]

        (
            masks_outputs_values,
            protos_output,
            protos_len,
        ) = get_segmentation_outputs(output, self.mask_outputs, self.protos_output)
        return outputs_values, masks_outputs_values, protos_output, protos_len

    @staticmethod
    def compute(
        outputs_values: list[np.ndarray],
        masks_outputs_values: list[np.ndarray],
        protos_output: np.ndarray,
        protos_len: int,
        *,
        conf_threshold: float,
        n_classes: int,
        iou_threshold: float,
        mask_conf: float,
        prompt: str,
        points: tuple[int, int] | None,
        point_label: int | None,
        bbox: tuple[int, int, int, int] | None,
    ) -> tuple[np.ndarray, int]:
        """Compute parser results from extracted tensors without sending messages.

        Args:
            outputs_values: Detection tensors ordered by output head.
            masks_outputs_values: Mask coefficient tensors ordered to match the
                detection heads.
            protos_output: Batched prototype tensor with shape ``(1, channels, height,
                width)``.
            protos_len: Number of prototype channels used by each mask coefficient
                vector.
            conf_threshold: Minimum detection confidence used to filter candidates.
            n_classes: Number of object classes encoded in the detection tensors.
            iou_threshold: Intersection-over-union threshold for non-maximum
                suppression.
            mask_conf: Probability threshold used to binarize mask logits.
            prompt: Mask selection mode: ``"everything"``, ``"bbox"``, or ``"point"``.
            points: Prompt point in image pixel coordinates for point selection.
            point_label: Point-prompt label used to include or exclude matching masks.
            bbox: Bounding-box prompt in image pixel coordinates.

        Returns:
            A pair of the merged instance mask and the number of selected masks. No
            selected masks produces a uint8 background mask with value 255 and count 0.

        Note:
            Uses `depthai_nodes.node.parsers.utils.fastsam.compute_fastsam_mask`; see
            that helper for tensor layout and validation details.
        """
        return compute_fastsam_mask(
            outputs_values,
            masks_outputs_values,
            protos_output,
            protos_len,
            conf_threshold=conf_threshold,
            n_classes=n_classes,
            iou_threshold=iou_threshold,
            mask_conf=mask_conf,
            prompt=prompt,
            points=points,
            point_label=point_label,
            bbox=bbox,
        )

    def emit(
        self, output: dai.NNData, results_masks: np.ndarray, mask_count: int
    ) -> None:
        """Create a ``dai.SegmentationMask`` message and send it on ``out``.

        Copies source timestamps and sequence number, and carries the source image
        transformation when present.

        Args:
            output: Neural network output carrying tensors and source timestamps,
                sequence number, and optional image transformation.
            results_masks: Merged instance mask returned by ``compute()``.
            mask_count: Number of selected masks, used for logging.
        """
        segmentation_message = create_segmentation_message(results_masks)
        transformation = output.getTransformation()
        if transformation is not None:
            segmentation_message.setTransformation(transformation)
        segmentation_message.setTimestamp(output.getTimestamp())
        segmentation_message.setSequenceNum(output.getSequenceNum())
        segmentation_message.setTimestampDevice(output.getTimestampDevice())
        self._logger.debug(f"Created segmentation message with {mask_count} masks")
        self.out.send(segmentation_message)
        self._logger.debug("Segmentation message sent successfully")
