import time
from enum import Enum

import numpy as np

from depthai_nodes.logging import get_logger
from depthai_nodes.node.parsers.utils import (
    normalize_bboxes,
    sigmoid,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from depthai_nodes.node.parsers.utils.masks_utils import process_single_mask
from depthai_nodes.node.parsers.utils.nms import nms

logger = get_logger(__name__)


class YOLOSubtype(str, Enum):
    V3 = "yolov3"
    V3T = "yolov3-tiny"
    V3U = "yolov3-u"
    V3UT = "yolov3-tinyu"
    V4 = "yolov4"
    V4T = "yolov4-tiny"
    V5 = "yolov5"
    V5U = "yolov5-u"
    V6 = "yolov6"
    V6R1 = "yolov6r1"  # NOTE: Semantically same as V6
    V6R2 = "yolov6r2"
    V7 = "yolov7"
    V8 = "yolov8"
    V9 = "yolov9"
    V10 = "yolov10"
    V11 = "yolov11"
    V12 = "yolov12"
    V26 = "yolo26"
    P = "yolo-p"
    GOLD = "yolo-gold"
    DEFAULT = ""


def resolve_yolo_strides(
    strides: list[int] | tuple[int, ...] | None,
    subtype: YOLOSubtype,
    num_outputs: int,
) -> list[int]:
    """Resolve YOLO strides from metadata or default fallback.

    Args:
        strides: Optional strides from NNArchive head metadata.
        subtype: YOLO subtype.
        num_outputs: Number of YOLO output heads.

    Returns:
        Resolved YOLO strides.
    """
    if strides is None:
        return (
            [8, 16, 32]
            if subtype not in [YOLOSubtype.V3UT, YOLOSubtype.V3T, YOLOSubtype.V4T]
            else [16, 32]
        )

    if not isinstance(strides, (list, tuple)):
        raise ValueError("`strides` must be a list or tuple of positive integers.")

    if not strides:
        raise ValueError("`strides` must not be empty.")

    resolved_strides = list(strides)

    if not all(
        isinstance(stride, int) and not isinstance(stride, bool)
        for stride in resolved_strides
    ):
        raise ValueError("All `strides` values must be integers.")

    if not all(stride > 0 for stride in resolved_strides):
        raise ValueError("All `strides` values must be positive.")

    if len(resolved_strides) != num_outputs:
        raise ValueError(
            "Number of `strides` must match number of YOLO outputs. "
            f"Got {len(resolved_strides)} strides for {num_outputs} outputs."
        )

    return resolved_strides


def make_grid_numpy(ny: int, nx: int, na: int) -> np.ndarray:
    """Create a grid of shape (1, na, ny, nx, 2)

    Args:
        ny: Number of y coordinates.
        nx: Number of x coordinates.
        na: Number of anchors.

    Returns:
        Grid.
    """
    yv, xv = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    return np.stack((xv, yv), 2).reshape(1, na, ny, nx, 2)


def non_max_suppression(
    prediction: np.ndarray,
    conf_thres: float = 0.5,
    iou_thres: float = 0.45,
    classes: list | None = None,
    num_classes: int = 1,
    agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 300,
    max_time_img: float = 0.05,
    max_nms: int = 30000,
    max_wh: int = 7680,
    kpts_mode: bool = False,
    det_mode: bool = False,
) -> list[np.ndarray]:
    """Performs Non-Maximum Suppression (NMS) on inference results.

    Args:
        prediction: Prediction from the model, shape = (batch_size, boxes, xy+wh+...)
        conf_thres: Confidence threshold.
        iou_thres: Intersection over union threshold.
        classes: For filtering by classes.
        num_classes: Number of classes.
        agnostic: Runs NMS on all boxes together rather than per class if True.
        multi_label: Multilabel classification.
        max_det: Limiting detections.
        max_time_img: Maximum time for processing an image.
        max_nms: Maximum number of boxes.
        max_wh: Maximum width and height.
        kpts_mode: Keypoints mode.
        det_mode: Detection only mode. If True, the output will only contain bbox
            detections.

    Returns:
        An array of detections. If det_mode is False, the detections may include kpts or
        segmentation outputs.
    """
    bs = prediction.shape[0]  # batch size

    offset = prediction.shape[2] - num_classes
    num_classes_check = prediction.shape[2] - offset

    nm = prediction.shape[2] - num_classes - 5
    pred_candidates = prediction[..., 4] > conf_thres  # candidates

    # Check the parameters.
    if num_classes != num_classes_check:
        raise ValueError(
            f"Number of classes {num_classes} does not match the model {num_classes_check}."
        )
    if conf_thres < 0 or conf_thres > 1:
        raise ValueError(
            f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0."
        )
    if iou_thres < 0 or iou_thres > 1:
        raise ValueError(
            f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0."
        )

    # Function settings.
    time_limit = 2.0 + max_time_img * bs  # seconds to quit after
    multi_label &= num_classes > 1  # multiple labels per box

    tik = time.time()
    output = [np.zeros((0, 6 + nm))] * prediction.shape[0]

    for img_idx, x in enumerate(prediction):  # image index, image inference
        x = x[pred_candidates[img_idx]]  # confidence

        # If no box remains, skip the next process.
        if not x.shape[0]:
            continue

        # (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh_to_xyxy(x[:, :4])
        cls = x[:, 5 : 5 + num_classes]
        other = x[:, 5 + num_classes :]  # Either kpts or pos

        if multi_label:
            box_idx, class_idx = (cls > conf_thres).nonzero(as_tuple=False).T
            x = np.concatenate(
                (
                    box[box_idx],
                    x[box_idx, class_idx + 5, None],
                    class_idx[:, None],
                    other[box_idx, :],
                ),
                1,
            )
        else:  # Only keep the class with highest scores.
            class_idx = np.expand_dims(cls.argmax(1), 1)
            conf = cls.max(1, keepdims=True)
            x = np.concatenate((box, conf, class_idx, other), 1)[
                conf.flatten() > conf_thres
            ]

        # Filter by class, only keep boxes whose category is in classes.
        if classes is not None:
            x = x[(x[:, 5:6] == np.array(classes)).any(1)]

        # Check shape
        num_box = x.shape[0]  # number of boxes
        if not num_box:  # no boxes kept.
            continue
        elif num_box > max_nms:  # excess max boxes' number.
            x = x[x[:, 4].argsort()[:max_nms]]  # sort by confidence

        # Batched NMS
        class_offset = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = (
            x[:, :4] + class_offset,
            x[:, 4][..., np.newaxis],
        )  # boxes (offset by class), scores
        keep_box_idx = np.array(
            nms(np.hstack((boxes, scores)).astype(np.float32, copy=False), iou_thres)
        )

        if keep_box_idx.shape[0] > max_det:  # limit detections
            keep_box_idx = keep_box_idx[:max_det]

        output[img_idx] = x[keep_box_idx]
        if (time.time() - tik) > time_limit:
            logger.info(f"NMS cost time exceed the limited {time_limit}s.")
            break  # time limit exceeded

    return output


def parse_yolo_output(
    out: np.ndarray,
    stride: int,
    num_outputs: int,
    anchors: np.ndarray | None = None,
    head_id: int = -1,
    kpts: np.ndarray | None = None,
    det_mode: bool = False,
    subtype: YOLOSubtype = YOLOSubtype.DEFAULT,
) -> np.ndarray:
    """Parse a single channel output of an YOLO model.

    Args:
        out: A single output of an YOLO model for the given channel.
        stride: Stride.
        num_outputs: Number of outputs of the model.
        anchors: Anchors for the given head.
        head_id: Head ID.
        kpts: A single output of keypoints for the given channel.
        det_mode: Detection only mode.
        subtype: YOLO version.

    Returns:
        Parsed output.
    """
    na = (
        anchors.shape[0] // 2 if anchors is not None else 1
    )  # number of anchors per head
    bs, _, ny, nx = out.shape  # bs - batch size, ny|nx - y and x of grid cells

    if subtype in [
        YOLOSubtype.P,
        YOLOSubtype.V5,
        YOLOSubtype.V5U,
        YOLOSubtype.V7,
        YOLOSubtype.V3,
        YOLOSubtype.V3T,
        YOLOSubtype.V4,
        YOLOSubtype.V4T,
    ]:
        grid = make_grid_numpy(ny, nx, 1)
    else:
        grid = make_grid_numpy(ny, nx, na)

    out = out.reshape(bs, na, num_outputs, ny, nx).transpose((0, 1, 3, 4, 2))

    if anchors is not None:
        if isinstance(anchors, np.ndarray):
            anchors = anchors.reshape(bs, -1, 1, 1, 2)
        else:
            anchors = np.array(anchors).reshape(bs, -1, 1, 1, 2)
        assert (
            anchors.shape[1] == na
        ), f"Anchor shape mismatch at dimension 1: {anchors.shape[1]} vs {na}"

        if subtype in [YOLOSubtype.V3, YOLOSubtype.V3T]:
            c_xy = out[..., 0:2] + grid
            wh = np.exp(out[..., 2:4])
        elif subtype in [YOLOSubtype.V4, YOLOSubtype.V4T]:
            raise NotImplementedError("YOLOv4 is not supported yet")
        else:
            c_xy = out[..., 0:2] * 2 - 0.5 + grid
            wh = (out[..., 2:4] * 2) ** 2

        out[..., 0:2] = c_xy * stride
        out[..., 2:4] = wh * anchors
    else:
        if subtype in [YOLOSubtype.V6R1, YOLOSubtype.V6]:
            c_xy = out[..., 0:2] + grid
            wh = np.exp(out[..., 2:4])
        else:
            x1y1 = grid - out[..., 0:2] + 0.5
            x2y2 = grid + out[..., 2:4] + 0.5
            c_xy = (x1y1 + x2y2) / 2
            wh = x2y2 - x1y1
        out[..., 0:2] = c_xy * stride
        out[..., 2:4] = wh * stride

    if det_mode:
        # Detection
        out = out.reshape(bs, -1, num_outputs)
    elif kpts is None:
        # Segmentation
        x_coors = np.tile(np.arange(0, nx), (ny, 1))
        x_coors = np.repeat(x_coors[np.newaxis, np.newaxis, ..., np.newaxis], 1, axis=1)

        y_coors = np.tile(np.arange(0, ny)[np.newaxis, ...].T, (1, nx))
        y_coors = np.repeat(y_coors[np.newaxis, np.newaxis, ..., np.newaxis], 1, axis=1)

        ai = (
            np.ones((bs, na, ny, nx))
            * np.arange(na)[np.newaxis, ..., np.newaxis, np.newaxis]
        )
        ai = ai[..., np.newaxis]
        hi = np.ones((bs, na, ny, nx, 1)) * head_id

        out = np.concatenate((out, hi, ai, x_coors, y_coors), axis=4).reshape(
            bs, na * ny * nx, -1
        )
    else:
        # Keypoints

        # NOTE: For now we omit "guessing" if sigmoid is applied, should be better handled with flags in NNarchive/Parser
        # sigmoid_applied = np.all((kpts[:, 2::3] >= 0) & (kpts[:, 2::3] <= 1))
        # if not sigmoid_applied:
        #     kpts[:, 2::3] = sigmoid(kpts[:, 2::3])

        kpts[:, 2::3] = sigmoid(kpts[:, 2::3])
        kpts_out = kpts.transpose(0, 2, 1)
        out = out.reshape(bs, ny * nx, -1)
        out = np.concatenate((out, kpts_out), axis=2)

    return out


def parse_kpts(
    kpts: np.ndarray, n_keypoints: int, img_shape: tuple[int, int]
) -> list[tuple[float, float, float]]:
    """Parse keypoints.

    Args:
        kpts: Result keypoints.
        n_keypoints: Number of keypoints.
        img_shape: Image shape of the model input in (height, width) format.

    Returns:
        Parsed keypoints.
    """
    h, w = img_shape
    kps = []
    ndim = len(kpts) // n_keypoints
    for idx in range(0, kpts.shape[0], ndim):
        x, y = kpts[idx] / w, kpts[idx + 1] / h
        conf = kpts[idx + 2] if ndim == 3 else 1.0
        kps.append((x, y, conf))
    return kps


def _apply_conf_and_topk(
    boxes: np.ndarray,
    conf: np.ndarray,
    cls_ids: np.ndarray,
    conf_threshold: float,
    max_det: int,
    auxiliary: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply confidence threshold and top-k filtering.

    Args:
        boxes: Bounding boxes array (A, 4).
        conf: Pre-computed confidence scores (A,).
        cls_ids: Class indices (A,).
        conf_threshold: Confidence threshold.
        max_det: Maximum number of detections.
        auxiliary: generic parameter for task-specific data (mask coefficients for
            segmentation and keypoints for pose) to be filtered according to the
            detections

    Returns:
        Tuple of (results array (K, 6), filtered auxiliary or None).
    """
    keep = conf >= conf_threshold

    if not np.any(keep):
        aux_shape = (0,) + auxiliary.shape[1:] if auxiliary is not None else None
        return np.zeros((0, 6), dtype=np.float32), (
            np.zeros(aux_shape, dtype=np.float32) if aux_shape else None
        )

    keep_indices = np.where(keep)[0]
    boxes = boxes[keep]
    conf = conf[keep]
    cls_ids = cls_ids[keep]
    aux_kept = auxiliary[keep_indices] if auxiliary is not None else None

    k = min(max_det, conf.shape[0])
    if conf.shape[0] > k:
        topk_idx = np.argpartition(-conf, k - 1)[:k]
        order = np.argsort(-conf[topk_idx])
        topk_idx = topk_idx[order]
    else:
        topk_idx = np.argsort(-conf)

    boxes = boxes[topk_idx]
    conf = conf[topk_idx]
    cls_ids = cls_ids[topk_idx]
    aux_kept = aux_kept[topk_idx] if aux_kept is not None else None

    results = np.concatenate([boxes, conf[:, None], cls_ids[:, None]], axis=1).astype(
        np.float32
    )

    return results, aux_kept


def decode_yolo26(
    raw: np.ndarray,
    conf_threshold: float,
    max_det: int,
    extra_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode YOLO26 output for detection, segmentation, or pose.

    YOLO26 end2end output is already decoded to xyxy pixel boxes and includes a
    pre-computed confidence score (ReduceMax over class scores) in column 4. This
    path only applies confidence thresholding and top-k filtering. It can also filter an
    auxiliary tensor such as mask coefficients or keypoints using the kept rows.

    Args:
        raw: Raw detection tensor (N, A, 5+nc) where columns are [x1, y1, x2, y2, conf,
            cls_0, ..., cls_nc-1].
        conf_threshold: Confidence threshold.
        max_det: Maximum number of detections.
        extra_raw: Optional auxiliary tensor (N, A, M) such as mask coefficients or
            keypoints. When provided the kept rows are returned as the second element.

    Returns:
        Tuple of (detection results (K, 6), kept auxiliary data (K, M) or None).
    """
    det_results = raw[0]  # (A, 5+nc)
    extra = extra_raw[0] if extra_raw is not None else None

    boxes = det_results[:, :4]
    conf = det_results[:, 4]  # pre-computed ReduceMax confidence
    cls_ids = det_results[:, 5:].argmax(axis=-1).astype(np.float32)

    results, kept_extra = _apply_conf_and_topk(
        boxes, conf, cls_ids, conf_threshold, max_det, extra
    )
    return results, kept_extra


def decode_yolo_output(
    yolo_outputs: list[np.ndarray],
    strides: list[int],
    anchors: np.ndarray | list[np.ndarray | None] | None = None,
    kpts: list[np.ndarray] | None = None,
    conf_thres: float = 0.5,
    iou_thres: float = 0.45,
    num_classes: int = 1,
    det_mode: bool = False,
    subtype: YOLOSubtype = YOLOSubtype.DEFAULT,
    max_nms: int = 3000,
) -> np.ndarray:
    """Decode the output of an YOLO instance segmentation or pose estimation model.

    Args:
        yolo_outputs: List of YOLO outputs.
        strides: List of strides.
        anchors: An optional array of anchors.
        kpts: An optional list of keypoints.
        conf_thres: Confidence threshold.
        iou_thres: Intersection over union threshold.
        num_classes: Number of classes.
        det_mode: Detection only mode. If True, the output will only contain bbox
            detections.
        subtype: YOLO version.
        max_nms: Maximum number of boxes to keep after NMS.

    Returns:
        NMS output.
    """
    if len(strides) != len(yolo_outputs):
        raise ValueError(
            "Number of `strides` must match number of YOLO outputs. "
            f"Got {len(strides)} strides for {len(yolo_outputs)} outputs."
        )

    num_outputs = num_classes + 5

    # 1. Parse and concatenate all head outputs efficiently
    filtered_outputs = []
    for i, (out_head, stride) in enumerate(zip(yolo_outputs, strides)):
        kpt = kpts[i] if kpts else None
        anchors_head = anchors[i] if anchors is not None else None
        out = parse_yolo_output(
            out_head,
            stride,
            num_outputs,
            anchors_head,
            head_id=i,
            kpts=kpt,
            det_mode=det_mode,
            subtype=subtype,
        )
        # Early filter: keep only predictions with objectness > conf_thres
        obj_scores = out[..., 4]
        mask = obj_scores > conf_thres
        if np.any(mask):
            filtered_outputs.append(out[mask])

    if not filtered_outputs:
        return np.zeros((0, num_outputs))  # no detections

    # 2. Concatenate all kept candidates at once
    output = np.concatenate(filtered_outputs, axis=0)
    if not np.unique(output[:, 4]).size == 1 and output.shape[0] > max_nms:
        idx = np.argsort(output[:, 4])[::-1][:max_nms]  # sort by objectness
        output = output[idx]

    # 3. Run NMS on filtered predictions (single batch)
    output_nms = non_max_suppression(
        output[None, ...],  # batch dim
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        num_classes=num_classes,
        max_nms=max_nms,
        det_mode=det_mode,
    )[0]

    return output_nms


def compute_yolo_detections(
    *,
    subtype: YOLOSubtype,
    layer_names: list[str],
    outputs_values: list[np.ndarray],
    strides: list[int] | None = None,
    conf_threshold: float,
    n_classes: int,
    iou_threshold: float,
    max_det: int,
    anchors: np.ndarray | list[list[list[float]]] | None,
    n_keypoints: int,
    label_names: list[str] | None,
    keypoint_label_names: list[str] | None,
    keypoint_edges: list[tuple[int, int]] | None,
    input_shape: tuple[int, int] | None = None,
    kpts_outputs: list[np.ndarray] | None = None,
    masks_outputs_values: list[np.ndarray] | None = None,
    protos_output: np.ndarray | None = None,
    protos_len: int | None = None,
    mask_conf: float = 0.5,
    v26_mask_coeffs: np.ndarray | None = None,
    v26_protos: np.ndarray | None = None,
    v26_pose_kpts: np.ndarray | None = None,
) -> dict[str, np.ndarray | list[str] | list[tuple[int, int]] | int | None]:
    """Decode YOLO detection, pose, or segmentation tensors.

    Args:
        subtype: YOLO variant controlling tensor decoding.
        layer_names: Output layer names used to distinguish detection, pose, and
            segmentation modes.
        outputs_values: Detection tensors ordered by output head.
        strides: Output head strides. If omitted, use the subtype-specific defaults.
        conf_threshold: Minimum detection confidence used to filter candidates.
        n_classes: Number of object classes encoded in the detection tensors.
        iou_threshold: Intersection-over-union threshold for non-maximum suppression.
        max_det: Maximum retained YOLO26 detections. Other subtypes use the
            suppression defaults in ``decode_yolo_output``.
        anchors: Precomputed anchor coordinates used to decode model predictions.
        n_keypoints: Number of keypoints encoded per prediction.
        label_names: Optional class-name lookup indexed by predicted class ID.
        keypoint_label_names: Optional names for the keypoints in each detection.
        keypoint_edges: Optional pairs of keypoint indexes defining skeleton edges.
        input_shape: Model input image shape as ``(height, width)``.
        kpts_outputs: Per-head pose tensors for non-YOLO26 models.
        masks_outputs_values: Mask coefficient tensors ordered to match the detection
            heads.
        protos_output: Batched prototype tensor with shape ``(1, channels, height,
            width)``.
        protos_len: Number of prototype channels used by each mask coefficient vector.
        mask_conf: Probability threshold used to binarize mask logits.
        v26_mask_coeffs: YOLO26 mask coefficients aligned with detection queries.
        v26_protos: YOLO26 prototype masks.
        v26_pose_kpts: YOLO26 pose coordinates and confidences aligned with detection
            queries.

    Returns:
        A dictionary containing ``mode`` (0 detection, 1 pose, 2 segmentation),
        normalized ``bboxes``, ``scores``, ``labels``, ``label_names``, ``keypoints``,
        ``keypoints_scores``, ``keypoint_label_names``, ``keypoint_edges``, and
        ``masks``. Boxes use center-XY/width/height. A segmentation mask contains int16
        detection indexes and -1 background; other modes return ``None`` for masks.

    Raises:
        ValueError: If required YOLO26 input geometry or detection outputs are missing,
            class/keypoint counts disagree with tensor shapes, or the mask instance
            count exceeds int16 capacity.
    """
    det_mode = 0
    kpts_mode = 1
    seg_mode = 2

    if subtype == YOLOSubtype.V26:
        if any("kpt_output" in name for name in layer_names):
            mode = kpts_mode
        elif any("output_masks" in name for name in layer_names):
            mode = seg_mode
        else:
            mode = det_mode
    elif any("kpt_output" in name for name in layer_names) and subtype != YOLOSubtype.P:
        mode = kpts_mode
    elif any("_masks" in name for name in layer_names) and subtype != YOLOSubtype.P:
        mode = seg_mode
    else:
        mode = det_mode

    if subtype == YOLOSubtype.V26:
        if input_shape is None:
            raise ValueError(
                "YOLO26 parsing requires model input shape in head_config."
            )

        if len(outputs_values) != 1:
            raise ValueError("YOLO26 requires detection output layer.")

        if mode == seg_mode:
            extra_raw = v26_mask_coeffs
        elif mode == kpts_mode:
            extra_raw = v26_pose_kpts
        else:
            extra_raw = None

        results, extra = decode_yolo26(
            outputs_values[0],
            conf_threshold,
            max_det,
            extra_raw=extra_raw,
        )

        if mode == seg_mode:
            v26_seg_mask_coeffs = extra
            v26_seg_protos = v26_protos
        elif mode == kpts_mode:
            v26_pose_kpts = extra
    else:
        resolved_strides = strides
        if resolved_strides is None:
            resolved_strides = (
                [8, 16, 32]
                if subtype not in [YOLOSubtype.V3UT, YOLOSubtype.V3T, YOLOSubtype.V4T]
                else [16, 32]
            )

        if input_shape is None:
            input_shape = tuple(
                dim * resolved_strides[0] for dim in outputs_values[0].shape[2:4]
            )

        if anchors is not None:
            anchors = np.array(anchors).reshape(len(resolved_strides), -1)
            n_anchors_per_head = anchors.shape[1] // 2
        else:
            n_anchors_per_head = 1

        num_classes_check = (outputs_values[0].shape[1] // n_anchors_per_head) - 5
        if num_classes_check != n_classes:
            raise ValueError(
                f"The provided number of classes {n_classes} does not match the model's {num_classes_check}."
            )

        if mode == kpts_mode:
            if kpts_outputs is None:
                raise ValueError("Keypoint tensors are required for YOLO pose parsing.")
            num_keypoints_check = kpts_outputs[0].shape[1] // 3
            if num_keypoints_check != n_keypoints:
                raise ValueError(
                    f"The provided number of keypoints {n_keypoints} does not match the model's {num_keypoints_check}."
                )

        results = decode_yolo_output(
            outputs_values,
            resolved_strides,
            anchors,
            kpts=kpts_outputs if mode == kpts_mode else None,
            conf_thres=conf_threshold,
            iou_thres=iou_threshold,
            num_classes=n_classes,
            det_mode=mode == det_mode,
            subtype=subtype,
        )

    bboxes = []
    labels = []
    mapped_label_names = []
    scores = []
    additional_output = []
    final_mask = None
    if mode == seg_mode:
        max_instance_id = np.iinfo(np.int16).max
        if results.shape[0] > max_instance_id + 1:
            raise ValueError(
                "YOLO segmentation can encode at most "
                f"{max_instance_id + 1} instance masks in SegmentationMask."
            )
        final_mask = np.full(input_shape, -1, dtype=np.int16)

    for i in range(results.shape[0]):
        bbox, conf, label, other = (
            results[i, :4],
            results[i, 4],
            results[i, 5].astype(int),
            results[i, 6:],
        )

        bbox = xyxy_to_xywh(bbox.reshape(1, 4))
        bbox = normalize_bboxes(bbox, height=input_shape[0], width=input_shape[1])[0]
        bboxes.append(bbox)
        labels.append(int(label))
        if label_names:
            label_idx = int(label)
            if label_idx < len(label_names):
                mapped_label_names.append(label_names[label_idx])
            else:
                mapped_label_names.append(f"class_{label_idx}")
        scores.append(conf)

        if mode == kpts_mode:
            if subtype == YOLOSubtype.V26:
                if v26_pose_kpts is None:
                    raise ValueError(
                        "Keypoint tensors are required for YOLO26 pose parsing."
                    )
                kpts = parse_kpts(v26_pose_kpts[i], n_keypoints, input_shape)
            else:
                kpts = parse_kpts(other, n_keypoints, input_shape)
            additional_output.append(kpts)
        elif mode == seg_mode:
            if subtype == YOLOSubtype.V26:
                if v26_seg_mask_coeffs is None or v26_seg_protos is None:
                    raise ValueError(
                        "Mask coefficients and prototypes are required for YOLO26 segmentation."
                    )
                mask_coeff = v26_seg_mask_coeffs[i]
                mask = process_single_mask(
                    v26_seg_protos,
                    mask_coeff,
                    mask_conf,
                    bbox,
                    input_shape,
                )
            else:
                if (
                    masks_outputs_values is None
                    or protos_output is None
                    or protos_len is None
                ):
                    raise ValueError(
                        "Mask coefficients and prototypes are required for YOLO segmentation."
                    )
                seg_coeff = other.astype(int)
                hi, ai, xi, yi = seg_coeff
                mask_coeff = masks_outputs_values[hi][
                    0, ai * protos_len : (ai + 1) * protos_len, yi, xi
                ]
                mask = process_single_mask(
                    protos_output[0],
                    mask_coeff,
                    mask_conf,
                    bbox,
                    input_shape,
                )
            assert final_mask is not None
            final_mask[mask > 0] = i

    bboxes = np.array(bboxes)
    bboxes = np.clip(bboxes, 0, 1)

    keypoints = np.array([])
    keypoints_scores = np.array([])
    if mode == kpts_mode:
        additional_output = np.array(additional_output)
        if additional_output.size > 0:
            keypoints = additional_output[:, :, :2]
            keypoints_scores = additional_output[:, :, 2]
        keypoints = np.clip(keypoints, 0, 1)

    return {
        "mode": mode,
        "bboxes": bboxes,
        "scores": np.array(scores),
        "labels": np.array(labels),
        "label_names": mapped_label_names,
        "keypoints": keypoints,
        "keypoints_scores": keypoints_scores,
        "keypoint_label_names": keypoint_label_names,
        "keypoint_edges": keypoint_edges,
        "masks": final_mask,
    }
