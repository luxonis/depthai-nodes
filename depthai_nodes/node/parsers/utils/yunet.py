from collections.abc import Callable, Sequence
from itertools import product

import numpy as np

from depthai_nodes.node.parsers.utils import normalize_bboxes
from depthai_nodes.node.parsers.utils.keypoints import normalize_keypoints


def manual_product(*args):
    """You can use this function instead of itertools.product."""
    if not args:
        return [()]
    result = [[]]
    for pool in args:
        result = [x + [y] for x in result for y in pool]
    return [tuple(x) for x in result]


def generate_anchors(
    input_size: tuple[int, int],
    min_sizes: list[list[int]] | None = None,
    strides: list[int] | None = None,
):
    """Generate a set of default bounding boxes, known as anchors. The code is taken from
    https://github.com/Kazuhito00/YuNet-ONNX-TFLite-Sample/tree/main

    Args:
        input_size: A tuple representing the width and height of the input image.
        min_sizes: A list of lists, where each inner list contains the minimum sizes of
            the anchors for different feature maps. If None then '[[10, 16, 24], [32,
            48], [64, 96], [128, 192, 256]]' will be used. Defaults to None.
        strides: Strides for each feature map layer. If None then '[8, 16, 32, 64]' will
            be used. Defaults to None.

    Returns:
        ``np.ndarray``: Anchors.
    """
    w, h = input_size

    if min_sizes is None:
        min_sizes = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
    if strides is None:
        strides = [8, 16, 32, 64]

    # Calculate sizes of different feature maps by progressively halving the dimensions of the input image.
    feature_map_2th = [int(int((h + 1) / 2) / 2), int(int((w + 1) / 2) / 2)]
    feature_map_3th = [int(feature_map_2th[0] / 2), int(feature_map_2th[1] / 2)]
    feature_map_4th = [int(feature_map_3th[0] / 2), int(feature_map_3th[1] / 2)]
    feature_map_5th = [int(feature_map_4th[0] / 2), int(feature_map_4th[1] / 2)]
    feature_map_6th = [int(feature_map_5th[0] / 2), int(feature_map_5th[1] / 2)]
    feature_maps = [feature_map_3th, feature_map_4th, feature_map_5th, feature_map_6th]

    # Generate anchors
    anchors = []
    for k, f in enumerate(feature_maps):
        min_sizes_k = min_sizes[k]
        for i, j in product(range(f[0]), range(f[1])):
            for min_size_k in min_sizes_k:
                s_kx = min_size_k / w
                s_ky = min_size_k / h

                cx = (j + 0.5) * strides[k] / w
                cy = (i + 0.5) * strides[k] / h

                anchors.append([cx, cy, s_kx, s_ky])

    anchors = np.array(anchors, dtype=np.float32)
    return anchors


def decode_detections(
    input_size: tuple[int, int],
    loc: np.ndarray,
    conf: np.ndarray,
    iou: np.ndarray,
    variance: list[float] | None = None,
):
    """Decodes the output of an object detection model by converting the model's
    predictions (localization, confidence, and IoU scores) into bounding boxes,
    keypoints, and scores. The code is taken from
    https://github.com/Kazuhito00/YuNet-ONNX-TFLite-Sample/tree/main

    Args:
        input_size: The size of the input image (height, width).
        loc: The predicted locations (or offsets) of the bounding boxes.
        conf: The predicted class confidence scores.
        iou: The predicted IoU (Intersection over Union) scores.
        variance: A list of variances used to decode the bounding box predictions. If
            None then [0.1,0.2] will be used. Defaults to None.

    Returns:
        ``tuple[np.ndarray, np.ndarray, np.ndarray]``: A tuple of bboxes, keypoints, and
            scores:

            - bboxes: NumPy array of shape (N, 4) containing the decoded bounding boxes
              in the format [x_min, y_min, width, height].
            - keypoints: A NumPy array of shape (N, 10) containing the decoded keypoint
              coordinates for each anchor.
            - scores: A NumPy array of shape (N, 1) containing the combined scores for
              each anchor.
    """

    w, h = input_size

    if variance is None:
        variance = [0.1, 0.2]

    anchors = generate_anchors(input_size)

    # Get scores
    cls_scores = conf[:, 1]
    iou_scores = iou[:, 0]
    _idx = np.where(iou_scores < 0.0)
    iou_scores[_idx] = 0.0
    _idx = np.where(iou_scores > 1.0)
    iou_scores[_idx] = 1.0
    scores = np.sqrt(cls_scores * iou_scores)
    scores = scores[:, np.newaxis]

    # Get bounding boxes
    scale = np.array((w, h))
    bboxes = np.hstack(
        (
            (anchors[:, 0:2] + loc[:, 0:2] * variance[0] * anchors[:, 2:4]) * scale,
            (anchors[:, 2:4] * np.exp(loc[:, 2:4] * variance)) * scale,
        )
    )
    bboxes[:, 0:2] -= bboxes[:, 2:4] / 2

    # Get keypoints
    keypoints = np.hstack(
        (
            (anchors[:, 0:2] + loc[:, 4:6] * variance[0] * anchors[:, 2:4]) * scale,
            (anchors[:, 0:2] + loc[:, 6:8] * variance[0] * anchors[:, 2:4]) * scale,
            (anchors[:, 0:2] + loc[:, 8:10] * variance[0] * anchors[:, 2:4]) * scale,
            (anchors[:, 0:2] + loc[:, 10:12] * variance[0] * anchors[:, 2:4]) * scale,
            (anchors[:, 0:2] + loc[:, 12:14] * variance[0] * anchors[:, 2:4]) * scale,
        )
    )

    return bboxes, keypoints, scores


def prune_detections(
    bboxes: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, conf_threshold: float
):
    """Prune detections based on confidence threshold.

    Args:
        bboxes: A numpy array of shape (N, 4) containing the bounding boxes.
        keypoints: A numpy array of shape (N, 10) containing the keypoints.
        scores: A numpy array of shape (N,) containing the scores.
        conf_threshold: The confidence threshold.

    Returns:
        ``tuple[np.ndarray, np.ndarray, np.ndarray]``: A tuple of bboxes, keypoints, and
            scores:

            - bboxes: NumPy array of shape (N, 4) containing the decoded bounding boxes
              in the format [x_min, y_min, width, height].
            - keypoints: A NumPy array of shape (N, 10) containing the decoded keypoint
              coordinates for each anchor.
            - scores: A NumPy array of shape (N, 1) containing the combined scores for
              each anchor.
    """

    keep_indices = np.where(scores.squeeze() > conf_threshold)
    return bboxes[keep_indices], keypoints[keep_indices], scores[keep_indices]


def format_detections(
    bboxes: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    input_size: tuple[int, int],
):
    """Format detections into a list of dictionaries.

    Args:
        bboxes: A numpy array of shape (N, 4) containing the bounding boxes.
        keypoints: A numpy array of shape (N, 10) containing the keypoints.
        scores: A numpy array of shape (N,) containing the scores.
        input_size: A tuple representing the width and height of the input image.

    Returns:
        ``tuple[np.ndarray, np.ndarray, np.ndarray]``: A tuple of bboxes, keypoints, and
            scores:

            - bboxes: NumPy array of shape (N, 4) containing the decoded bounding boxes
              in the format [x_min, y_min, width, height].
            - keypoints: A NumPy array of shape (N, 10) containing the decoded keypoint
              coordinates for each anchor.
            - scores: A NumPy array of shape (N, 1) containing the combined scores for
              each anchor.
    """

    w, h = input_size

    bboxes = normalize_bboxes(bboxes, height=h, width=w)

    keypoints = keypoints.astype(np.int32)
    keypoints = keypoints.reshape(-1, 2)
    keypoints = normalize_keypoints(keypoints, height=h, width=w)
    keypoints = keypoints.reshape(-1, 5, 2)  # (N,2) to (N,5,2)

    scores = np.array([scores]).flatten()

    return bboxes, keypoints, scores


def decode_and_prune_detections(
    input_size: tuple[int, int],
    loc: np.ndarray,
    conf: np.ndarray,
    iou: np.ndarray,
    conf_threshold: float,
    anchors: np.ndarray,
    variance: list[float] | None = None,
):
    """Optimized function that combines decode_detections and prune_detections. Performs
    early pruning to avoid processing low-confidence detections.

    Args:
        input_size: The size of the input image (width, height).
        loc: The predicted locations (or offsets) of the bounding boxes.
        conf: The predicted class confidence scores.
        iou: The predicted IoU (Intersection over Union) scores.
        conf_threshold: The confidence threshold for pruning.
        anchors: Pre-computed anchors to avoid regeneration.
        variance: A list of variances used to decode the bounding box predictions.

    Returns:
        A tuple of bboxes, keypoints, and scores.
    """
    w, h = input_size

    if variance is None:
        variance = [0.1, 0.2]

    # Convert variance to numpy arrays for vectorized operations
    var0 = variance[0]
    var1 = variance[1]

    # Get scores and apply early pruning
    cls_scores = conf[:, 1]
    iou_scores = np.clip(iou[:, 0], 0.0, 1.0)  # Clip in one operation
    scores = np.sqrt(cls_scores * iou_scores)

    # Early pruning - only process detections above threshold
    keep_mask = scores > conf_threshold
    if not np.any(keep_mask):
        # Return empty arrays if no detections pass threshold
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 10), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
        )

    # Filter all inputs early
    loc_filtered = loc[keep_mask]
    anchors_filtered = anchors[keep_mask]
    scores_filtered = scores[keep_mask]

    # Pre-compute scale and anchor components
    scale = np.array([w, h], dtype=np.float32)
    anchor_xy = anchors_filtered[:, 0:2]
    anchor_wh = anchors_filtered[:, 2:4]

    # Compute bounding boxes with vectorized operations
    # Center coordinates
    center_xy = (anchor_xy + loc_filtered[:, 0:2] * var0 * anchor_wh) * scale
    # Width and height
    wh = (anchor_wh * np.exp(loc_filtered[:, 2:4] * var1)) * scale
    # Convert to top-left format
    top_left = center_xy - wh / 2
    bboxes = np.hstack((top_left, wh))

    # Vectorized keypoint computation
    keypoints = np.zeros((len(anchors_filtered), 10), dtype=np.float32)
    for i in range(5):
        start_idx = 4 + i * 2
        end_idx = start_idx + 2
        keypoint_xy = (
            anchor_xy + loc_filtered[:, start_idx:end_idx] * var0 * anchor_wh
        ) * scale
        keypoints[:, i * 2 : (i + 1) * 2] = keypoint_xy

    scores_filtered = scores_filtered[:, np.newaxis]

    return bboxes, keypoints, scores_filtered


def compute_yunet_detections(
    *,
    input_size: tuple[int, int],
    loc: np.ndarray,
    conf: np.ndarray,
    iou: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int,
    anchors: np.ndarray,
    label_names: list[str] | None = None,
    nms_fn: Callable[..., Sequence[int] | np.ndarray],
    top_left_wh_to_xywh_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str] | None]:
    """Decode YuNet tensors, filter scores, and suppress overlapping faces.

    Args:
        input_size: Model input size as ``(width, height)``.
        loc: Per-anchor box and five-landmark offsets.
        conf: Per-anchor class-confidence tensor.
        iou: Per-anchor IoU confidence tensor.
        conf_threshold: Minimum detection confidence used to filter candidates.
        iou_threshold: Intersection-over-union threshold for non-maximum suppression.
        max_det: Maximum number of detection candidates to retain or consider during
            suppression.
        anchors: Precomputed anchor coordinates used to decode model predictions.
        label_names: Optional class-name lookup indexed by predicted class ID.
        nms_fn: Suppression callable accepting boxes, scores, confidence/IoU thresholds,
            and ``max_det``; returns retained indexes.
        top_left_wh_to_xywh_fn: Callable converting top-left XY/width/height boxes to
            center-XY/width/height.

    Returns:
        Normalized center-XY/width/height boxes, five normalized XY landmarks per face,
        scores, zero-valued class IDs, and optional class names. No candidates produces
        empty arrays.
    """
    bboxes, keypoints, scores = decode_and_prune_detections(
        input_size=input_size,
        loc=loc,
        conf=conf,
        iou=iou,
        conf_threshold=conf_threshold,
        anchors=anchors,
    )

    if len(bboxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.array([], dtype=int),
            [] if label_names is not None else None,
        )

    bboxes, keypoints, scores = format_detections(
        bboxes=bboxes,
        keypoints=keypoints,
        scores=scores,
        input_size=input_size,
    )

    keep_indices = nms_fn(
        bboxes=bboxes,
        scores=scores,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_det=max_det,
    )

    bboxes = top_left_wh_to_xywh_fn(bboxes[keep_indices])
    keypoints = keypoints[keep_indices]
    scores = scores[keep_indices]

    bboxes = np.clip(bboxes, 0, 1)
    keypoints = np.clip(keypoints, 0, 1)

    labels = np.zeros(len(bboxes), dtype=int)
    mapped_label_names = (
        [label_names[label] for label in labels] if label_names else None
    )
    return bboxes, keypoints, scores, labels, mapped_label_names
