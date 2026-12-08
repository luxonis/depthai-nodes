from typing import Any

import cv2
import numpy as np

from depthai_nodes.node.parsers.utils.masks_utils import (
    probability_to_logit_threshold,
)
from depthai_nodes.node.parsers.utils.yolo import (
    decode_yolo_output,
)


def box_prompt(
    masks: np.ndarray, bbox: tuple[int, int, int, int], orig_shape: tuple[int, int]
) -> np.ndarray:
    """Modifies the bounding box properties and calculates IoU between masks and
    bounding box.

    Source:
    https://github.com/ultralytics/ultralytics/blob/8094df3c474fe83d874fd83da19f704205e1eef3/ultralytics/models/fastsam/prompt.py#L284
    Modified so it uses numpy instead of torch.

    Args:
        masks: The resulting masks of the FastSAM model
        bbox: The prompt bounding box coordinates
        orig_shape: The original shape of the image

    Returns:
        The modified masks
    """
    box = list(bbox)
    if masks is not None:
        assert box[2] != 0 and box[3] != 0
        target_height, target_width = orig_shape
        h, w = masks.shape[1:3]
        if h != target_height or w != target_width:
            box = [
                int(box[0] * w / target_width),
                int(box[1] * h / target_height),
                int(box[2] * w / target_width),
                int(box[3] * h / target_height),
            ]
        box[0] = max(round(box[0]), 0)
        box[1] = max(round(box[1]), 0)
        box[2] = min(round(box[2]), w)
        box[3] = min(round(box[3]), h)

        bbox_area = (box[3] - box[1]) * (box[2] - box[0])

        masks_area = np.sum(masks[:, box[1] : box[3], box[0] : box[2]], axis=(1, 2))
        orig_masks_area = np.sum(masks, axis=(1, 2))

        union = bbox_area + orig_masks_area - masks_area
        iou = masks_area / union
        max_iou_index = np.argmax(iou)

        masks = masks[max_iou_index]
    return masks.reshape(1, masks.shape[0], masks.shape[1])


def format_results(
    bboxes: np.ndarray, masks: np.ndarray, filter: int = 0
) -> list[dict[str, Any]]:
    """Formats detection results into list of annotations each containing ID,
    segmentation, bounding box, score and area.

    Source:
    https://github.com/ultralytics/ultralytics/blob/8094df3c474fe83d874fd83da19f704205e1eef3/ultralytics/models/fastsam/prompt.py#L59

    Args:
        bboxes: The bounding boxes of the detected objects
        masks: The masks of the detected objects
        filter: The filter value

    Returns:
        The formatted annotations
    """
    annotations = []
    n = len(masks) if masks is not None else 0
    for i in range(n):
        mask = masks[i] == 1.0
        if np.sum(mask) >= filter:
            annotation = {
                "id": i,
                "segmentation": mask,
                "bbox": bboxes[i][:4],
                "score": bboxes[i][4],
            }
            annotation["area"] = annotation["segmentation"].sum()
            annotations.append(annotation)
    return annotations


def point_prompt(
    bboxes: np.ndarray,
    masks: np.ndarray,
    points: list[tuple[int, int]],
    pointlabel: list[int],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """Adjusts points on detected masks based on user input and returns the modified
    results.

    Source:
    https://github.com/ultralytics/ultralytics/blob/8094df3c474fe83d874fd83da19f704205e1eef3/ultralytics/models/fastsam/prompt.py#L317
    Modified so it uses numpy instead of torch.

    Args:
        bboxes: The bounding boxes of the detected objects
        masks: The masks of the detected objects
        points: The points to adjust
        pointlabel: The point labels
        orig_shape: The original shape of the image

    Returns:
        The modified masks
    """
    if masks is not None:
        annotations = format_results(bboxes, masks, 0)
        target_height, target_width = orig_shape
        h = annotations[0]["segmentation"].shape[0]
        w = annotations[0]["segmentation"].shape[1]
        if h != target_height or w != target_width:
            points = [
                (int(point[0] * w / target_width), int(point[1] * h / target_height))
                for point in points
            ]
        onemask = np.zeros((h, w))
        for annotation in annotations:
            mask = (
                annotation["segmentation"]
                if isinstance(annotation, dict)
                else annotation
            )
            for i, point in enumerate(points):
                if mask[point[1], point[0]] == 1 and pointlabel[i] == 1:
                    onemask += mask
                if mask[point[1], point[0]] == 1 and pointlabel[i] == 0:
                    onemask -= mask
        onemask = onemask >= 1
        masks = (
            np.array([onemask]) if onemask.any() else np.empty((0, h, w), dtype=bool)
        )
    return masks


def adjust_bboxes_to_image_border(
    boxes: np.ndarray, image_shape: tuple[int, int], threshold: int = 20
) -> np.ndarray:
    """Source:
    https://github.com/ultralytics/ultralytics/blob/8094df3c474fe83d874fd83da19f704205e1eef3/ultralytics/models/fastsam/utils.py#L6
    (Ultralytics)
    Adjust bounding boxes to stick to image border if they are within a certain
    threshold.

    Args:
        boxes: Bounding boxes
        image_shape: Image shape
        threshold: Pixel threshold

    Returns:
        Adjusted bounding boxes
    """
    # Image dimensions
    h, w = image_shape

    # Adjust boxes
    boxes[boxes[:, 0] < threshold, 0] = 0  # x1
    boxes[boxes[:, 1] < threshold, 1] = 0  # y1
    boxes[boxes[:, 2] > w - threshold, 2] = w  # x2
    boxes[boxes[:, 3] > h - threshold, 3] = h  # y2
    return boxes


def bbox_iou(
    box1: np.ndarray,
    boxes: np.ndarray,
    iou_thres: float = 0.9,
    image_shape: tuple[int, int] = (640, 640),
    raw_output: bool = False,
) -> np.ndarray:
    """Source:
    https://github.com/ultralytics/ultralytics/blob/8094df3c474fe83d874fd83da19f704205e1eef3/ultralytics/models/fastsam/utils.py#L30
    (Ultralytics - rewritten to numpy)
    Compute the Intersection-Over-Union of a bounding box with respect to an array of
    other bounding boxes.

    Args:
        box1: Array of shape (4, ) representing a single bounding box.
        boxes: Array of shape (n, 4) representing multiple bounding boxes.
        iou_thres: IoU threshold
        image_shape: Image shape (height, width)
        raw_output: If True, return the raw IoU values instead of the indices

    Returns:
        Indices of boxes with IoU > thres, or the raw IoU values if raw_output is True
    """
    boxes = adjust_bboxes_to_image_border(boxes, image_shape)

    # Obtain coordinates for intersections
    x1 = np.maximum(box1[0], boxes[:, 0])
    y1 = np.maximum(box1[1], boxes[:, 1])
    x2 = np.minimum(box1[2], boxes[:, 2])
    y2 = np.minimum(box1[3], boxes[:, 3])

    # Compute the area of intersection
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    # Compute the area of both individual boxes
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    # Compute the area of union
    union = box1_area + box2_area - intersection

    # Compute the IoU
    iou = intersection / union  # Should be shape (n, )
    if raw_output:
        return iou if iou.size > 0 else np.array([])

    # Return indices of boxes with IoU > thres
    return np.flatnonzero(iou > iou_thres)


def decode_fastsam_output(
    outputs: list[np.ndarray],
    strides: list[int],
    anchors: list[np.ndarray | None],
    img_shape: tuple[int, int],
    conf_thres: float = 0.5,
    iou_thres: float = 0.45,
    num_classes: int = 1,
) -> np.ndarray:
    """Decode the output of the FastSAM model.

    Args:
        outputs: List of FastSAM outputs
        strides: List of strides
        anchors: List of anchors
        img_shape: Image shape
        conf_thres: Confidence threshold
        iou_thres: IoU threshold
        num_classes: Number of classes

    Returns:
        NMS output
    """
    output_nms = decode_yolo_output(
        yolo_outputs=outputs,
        strides=strides,
        anchors=anchors,
        kpts=None,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        num_classes=num_classes,
    )

    full_box = np.zeros(output_nms.shape[1])
    full_box[2], full_box[3], full_box[4], full_box[6:] = (
        img_shape[1],
        img_shape[0],
        1.0,
        1.0,
    )
    full_box = full_box.reshape((1, -1))
    critical_iou_index = bbox_iou(
        full_box[0][:4], output_nms[:, :4], iou_thres=0.9, image_shape=img_shape
    )
    if critical_iou_index.size > 0:
        idxs = critical_iou_index
        idx = idxs[np.argmax(output_nms[idxs, 4])]  # best confidence

        full_box[0, 4] = output_nms[idx, 4]
        full_box[0, 6:] = output_nms[idx, 6:]
        output_nms[idx] = full_box[0]

    return output_nms


def build_mask_coeffs(
    parsed_results: np.ndarray,
    masks_outputs_values: list[np.ndarray],
    protos_len: int,
) -> np.ndarray:
    """Gather mask coefficients for all detections, grouped by head.

    Args:
        parsed_results: FastSAM decoded outputs
        masks_outputs_values: Model mask outputs
        protos_len: Number of protos
    """
    num_results = parsed_results.shape[0]
    seg_coeffs = parsed_results[:, 6:].astype(int)
    hi = seg_coeffs[:, 0]
    ai = seg_coeffs[:, 1]
    xi = seg_coeffs[:, 2]
    yi = seg_coeffs[:, 3]

    mask_coeffs = np.empty((num_results, protos_len), dtype=np.float32)
    coeff_indices = np.arange(protos_len)
    for head_idx, mask_values in enumerate(masks_outputs_values):
        selected = np.where(hi == head_idx)[0]
        if selected.size == 0:
            continue
        channel_indices = ai[selected, None] * protos_len + coeff_indices
        mask_coeffs[selected] = mask_values[0][
            channel_indices,
            yi[selected, None],
            xi[selected, None],
        ]
    return mask_coeffs


def process_masks(
    parsed_results: np.ndarray,
    mask_coeffs: np.ndarray,
    protos: np.ndarray,
    orig_shape: tuple[int, int],
    mask_conf: float,
) -> np.ndarray:
    """Process output into full-size masks for all detections.

    Args:
        parsed_results: FastSAM decoded outputs
        mask_coeffs: Mask coefficients
        protos: Protos from model output
        orig_shape: Input shape of the model
        mask_conf: Mask confidence
    """
    num_results = parsed_results.shape[0]
    out_w, out_h = orig_shape[0], orig_shape[1]
    logit_threshold = probability_to_logit_threshold(mask_conf)

    results_masks = np.empty((num_results, out_h, out_w), dtype=np.uint8)
    bboxes_int = parsed_results[:, :4].astype(int)
    bboxes_clamped = np.clip(
        bboxes_int,
        a_min=np.array([0, 0, 0, 0], dtype=bboxes_int.dtype),
        a_max=np.array([out_w, out_h, out_w, out_h], dtype=bboxes_int.dtype),
    )
    mask_resized = np.empty((out_h, out_w), dtype=np.float32)

    for idx in range(num_results):
        mask_logits = np.sum(protos * mask_coeffs[idx][:, None, None], axis=0)
        cv2.resize(
            mask_logits,
            (out_w, out_h),
            dst=mask_resized,
            interpolation=cv2.INTER_LINEAR,
        )
        np.greater(mask_resized, logit_threshold, out=results_masks[idx])

        x1, y1, x2, y2 = bboxes_clamped[idx]
        current_mask = results_masks[idx]

        if y1 > 0:
            current_mask[:y1, :] = 0
        if y2 < out_h:
            current_mask[y2:, :] = 0
        if x1 > 0:
            current_mask[:, :x1] = 0
        if x2 < out_w:
            current_mask[:, x2:] = 0

    return results_masks


def merge_masks(masks: np.ndarray) -> np.ndarray:
    """Merge masks to a 2D array where each object is represented by a unique label.

    Args:
        masks: 3D array of masks

    Returns:
        2D array of masks
    """
    if masks.ndim == 3:
        n, height, width = masks.shape
    else:
        raise ValueError("Masks must be a 3D array.")

    merged_masks = np.full((height, width), 255, dtype=np.uint8)
    for i in range(n):
        merged_masks[masks[i] > 0] = i

    return merged_masks


def compute_fastsam_mask(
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
    """Decode FastSAM outputs and apply the configured mask prompt.

    Args:
        outputs_values: Detection tensors ordered by output head.
        masks_outputs_values: Mask coefficient tensors ordered to match the detection
            heads.
        protos_output: Batched prototype tensor with shape ``(1, channels, height,
            width)``.
        protos_len: Number of prototype channels used by each mask coefficient vector.
        conf_threshold: Minimum detection confidence used to filter candidates.
        n_classes: Number of object classes encoded in the detection tensors.
        iou_threshold: Intersection-over-union threshold for non-maximum suppression.
        mask_conf: Probability threshold used to binarize mask logits.
        prompt: Mask selection mode: ``"everything"``, ``"bbox"``, or ``"point"``.
        points: Prompt point in image pixel coordinates for point selection.
        point_label: Point-prompt label used to include or exclude matching masks.
        bbox: Bounding-box prompt in image pixel coordinates.

    Returns:
        A pair of the merged instance mask and the number of selected masks. No selected
        masks produces a uint8 background mask with value 255 and count 0.
    """
    width = outputs_values[0].shape[3] * 8
    height = outputs_values[0].shape[2] * 8
    input_shape = (width, height)

    results = decode_fastsam_output(
        outputs_values,
        [8, 16, 32],
        [None, None, None],
        img_shape=input_shape[::-1],
        conf_thres=conf_threshold,
        iou_thres=iou_threshold,
        num_classes=n_classes,
    )

    if results.shape[0] == 0:
        results_masks = np.array([])
    else:
        results_bboxes = np.concatenate(
            [
                results[:, :4].astype(int),
                results[:, 4:5],
                results[:, 5:6].astype(int),
            ],
            axis=1,
        )
        mask_coeffs = build_mask_coeffs(
            parsed_results=results,
            masks_outputs_values=masks_outputs_values,
            protos_len=protos_len,
        )
        results_masks = process_masks(
            parsed_results=results,
            mask_coeffs=mask_coeffs,
            protos=protos_output[0],
            orig_shape=input_shape,
            mask_conf=mask_conf,
        )

        if prompt == "bbox":
            if bbox is None:
                raise ValueError("A bounding box is required for the bbox prompt.")
            results_masks = box_prompt(
                results_masks, bbox=bbox, orig_shape=input_shape[::-1]
            )
        elif prompt == "point":
            if points is None or point_label is None:
                raise ValueError(
                    "A point and point label are required for the point prompt."
                )
            results_masks = point_prompt(
                results_bboxes,
                results_masks,
                points=[points],
                pointlabel=[point_label],
                orig_shape=input_shape[::-1],
            )

    if len(results_masks) == 0:
        results_masks = np.full((1, height, width), -1, dtype=np.int16)
        results_mask_count = 0
    else:
        results_mask_count = len(results_masks)

    return merge_masks(results_masks), results_mask_count
