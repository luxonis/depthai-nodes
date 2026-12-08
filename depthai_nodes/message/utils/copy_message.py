import copy
from typing import Protocol, TypeVar, cast, overload

import depthai as dai

_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)
_DetectionT = TypeVar("_DetectionT", bound=dai.ImgDetection | dai.SpatialImgDetection)


class _Copyable(Protocol[_T_co]):
    def copy(self) -> _T_co:
        ...


@overload
def copy_message(msg: _Copyable[_T]) -> _T:
    ...


@overload
def copy_message(msg: _T) -> _T:
    ...


def copy_message(msg: object) -> object:
    """Copy a DepthAI message using the first supported copying strategy.

    Prefer the message's native ``copy()`` method, then the supported custom
    message copiers, and finally ``copy.deepcopy``. Buffer ownership follows the
    selected strategy; native copies may share underlying pixel storage.

    Args:
        msg: Message to copy.

    Returns:
        A copy of the input message.

    Raises:
        TypeError: If no copying strategy supports the message type.
    """

    # 1st attempt: native .copy() method
    if hasattr(msg, "copy"):
        return cast(_Copyable[object], msg).copy()

    # 2nd attempt: custom copy implementation
    try:
        return _copy(msg)
    except TypeError:
        pass

    # 3rd attempt: deepcopy (the most general approach)
    try:
        return copy.deepcopy(msg)
    except TypeError as e:
        raise TypeError(f"Copying of message type {type(msg)} is not supported.") from e


def _copy(msg: object) -> object:
    def _copy_metadata(msg: _T) -> _T:
        msg_type = type(msg)
        msg_copy = msg_type()
        if isinstance(msg, dai.Buffer):
            cast(dai.Buffer, msg_copy).setBufferMetadataFrom(msg)
        else:
            for getter, setter in (
                ("getSequenceNum", "setSequenceNum"),
                ("getTimestamp", "setTimestamp"),
                ("getTimestampDevice", "setTimestampDevice"),
            ):
                if hasattr(msg, getter):
                    getattr(msg_copy, setter)(getattr(msg, getter)())
        if hasattr(msg, "getTransformation"):
            transformation = cast(dai.Transformable, msg).getTransformation()
            if transformation is not None:
                cast(dai.Transformable, msg_copy).setTransformation(transformation)
        return msg_copy

    def _copy_img_frame(img_frame: dai.ImgFrame) -> dai.ImgFrame:
        img_frame_copy = _copy_metadata(img_frame)
        img_frame_copy.setCvFrame(img_frame.getCvFrame(), img_frame.getType())
        img_frame_copy.setCategory(img_frame.getCategory())
        return img_frame_copy

    def _copy_segmentation_mask(
        segmentation_mask: dai.SegmentationMask,
    ) -> dai.SegmentationMask:
        segmentation_mask_copy = _copy_metadata(segmentation_mask)
        assert isinstance(segmentation_mask_copy, dai.SegmentationMask)
        segmentation_mask_copy.setCvMask(segmentation_mask.getCvMask().copy())
        segmentation_mask_copy.setLabels(segmentation_mask.getLabels())
        return segmentation_mask_copy

    def _copy_img_detection(
        img_det: _DetectionT,
    ) -> _DetectionT:
        assert isinstance(img_det, (dai.ImgDetection, dai.SpatialImgDetection))
        img_det_copy = _copy_metadata(img_det)
        assert isinstance(img_det_copy, (dai.ImgDetection, dai.SpatialImgDetection))
        if isinstance(img_det, dai.SpatialImgDetection):
            assert isinstance(img_det_copy, dai.SpatialImgDetection)
            img_det_copy.spatialCoordinates = img_det.spatialCoordinates
            img_det_copy.boundingBoxMapping = img_det.boundingBoxMapping
        img_det_copy.label = img_det.label
        img_det_copy.labelName = img_det.labelName
        img_det_copy.confidence = img_det.confidence
        img_det_copy.setBoundingBox(_copy_rotated_rect(img_det.getBoundingBox()))
        if isinstance(img_det, dai.SpatialImgDetection):
            assert isinstance(img_det_copy, dai.SpatialImgDetection)
            img_det_copy.setKeypoints(
                [
                    dai.SpatialKeypoint(
                        imageCoordinates=_copy_point3f(keypoint.imageCoordinates),
                        spatialCoordinates=_copy_point3f(keypoint.spatialCoordinates),
                        confidence=keypoint.confidence,
                        label=keypoint.label,
                        labelName=keypoint.labelName,
                    )
                    for keypoint in img_det.getKeypoints()
                ]
            )
        else:
            assert isinstance(img_det_copy, dai.ImgDetection)
            img_det_copy.setKeypoints(_copy_keypoints(img_det.getKeypoints()))
        img_det_copy.setEdges(copy.deepcopy(img_det.getEdges()))
        return img_det_copy

    def _copy_img_detections(
        img_dets: dai.ImgDetections | dai.SpatialImgDetections,
    ) -> dai.ImgDetections | dai.SpatialImgDetections:
        assert isinstance(img_dets, (dai.ImgDetections, dai.SpatialImgDetections))
        img_dets_copy = _copy_metadata(img_dets)
        if isinstance(img_dets, dai.ImgDetections):
            assert isinstance(img_dets_copy, dai.ImgDetections)
            masks = img_dets.getCvSegmentationMask()
            if masks is not None:
                img_dets_copy.setCvSegmentationMask(masks)
            img_dets_copy.detections = [
                _copy_img_detection(img_det) for img_det in img_dets.detections
            ]
        else:
            assert isinstance(img_dets_copy, dai.SpatialImgDetections)
            img_dets_copy.detections = [
                _copy_img_detection(img_det) for img_det in img_dets.detections
            ]
        return img_dets_copy

    def _copy_keypoints(keypoints: list[dai.Keypoint]) -> list[dai.Keypoint]:
        keypoints_copy = [_copy_keypoint(keypoint) for keypoint in keypoints]
        return keypoints_copy

    def _copy_keypoints_list(keypoints: dai.KeypointsList) -> dai.KeypointsList:
        return dai.KeypointsList(
            keypoints=_copy_keypoints(keypoints.getKeypoints()),
            edges=copy.deepcopy(keypoints.getEdges()),
        )

    # depthai >= 3.12 tracks whether `normalized` was set explicitly
    # (`hasNormalized`); otherwise `isNormalized()` infers it from the values.
    # Passing the inferred value to the constructor would turn it into an
    # explicit one, so only pass it when the source had it set explicitly.
    def _copy_point2f(point2f: dai.Point2f) -> dai.Point2f:
        if not getattr(point2f, "hasNormalized", True):
            return dai.Point2f(x=point2f.x, y=point2f.y)
        return dai.Point2f(
            x=point2f.x,
            y=point2f.y,
            normalized=point2f.isNormalized(),
        )

    def _copy_size2f(size2f: dai.Size2f) -> dai.Size2f:
        if not getattr(size2f, "hasNormalized", True):
            return dai.Size2f(width=size2f.width, height=size2f.height)
        return dai.Size2f(
            width=size2f.width,
            height=size2f.height,
            normalized=size2f.isNormalized(),
        )

    def _copy_point3f(point3f: dai.Point3f) -> dai.Point3f:
        return dai.Point3f(x=point3f.x, y=point3f.y, z=point3f.z)

    def _copy_keypoint(keypoint: dai.Keypoint) -> dai.Keypoint:
        return dai.Keypoint(
            coordinates=_copy_point3f(keypoint.imageCoordinates),
            confidence=keypoint.confidence,
            label=keypoint.label,
            labelName=keypoint.labelName,
        )

    def _copy_rotated_rect(rotated_rect: dai.RotatedRect) -> dai.RotatedRect:
        return dai.RotatedRect(
            center=_copy_point2f(rotated_rect.center),
            size=_copy_size2f(rotated_rect.size),
            angle=rotated_rect.angle,
        )

    def _copy_beta_message(msg: dai.Buffer) -> dai.Buffer:
        if isinstance(msg, dai.beta.Classifications):
            msg_copy = _copy_metadata(msg)
            msg_copy.classes = list(msg.classes)
            msg_copy.scores = msg.scores.copy()
        elif isinstance(msg, dai.beta.Clusters):
            msg_copy = _copy_metadata(msg)
            clusters = []
            for cluster in msg.clusters:
                cluster_copy = dai.beta.Cluster()
                cluster_copy.label = cluster.label
                cluster_copy.points = dai.VectorPoint2f(
                    [_copy_point2f(point) for point in cluster.points]
                )
                clusters.append(cluster_copy)
            msg_copy.clusters = clusters
        elif isinstance(msg, dai.beta.Keypoints):
            msg_copy = _copy_metadata(msg)
            msg_copy.setKeypoints(
                _copy_keypoints(msg.getKeypoints()), copy.deepcopy(msg.getEdges())
            )
        elif isinstance(msg, dai.beta.Lines):
            msg_copy = _copy_metadata(msg)
            lines = []
            for line in msg.lines:
                line_copy = dai.beta.Line()
                line_copy.startPoint = _copy_point2f(line.startPoint)
                line_copy.endPoint = _copy_point2f(line.endPoint)
                line_copy.confidence = line.confidence
                lines.append(line_copy)
            msg_copy.lines = lines
        elif isinstance(msg, dai.beta.Map2D):
            msg_copy = _copy_metadata(msg)
            map_array = msg.getMap()
            if map_array.size > 0:
                msg_copy.setMap(map_array.copy())
        elif isinstance(msg, dai.beta.Predictions):
            msg_copy = _copy_metadata(msg)
            predictions = []
            for prediction in msg.predictions:
                prediction_copy = dai.beta.Prediction()
                prediction_copy.prediction = prediction.prediction
                predictions.append(prediction_copy)
            msg_copy.predictions = predictions
        else:
            raise TypeError(f"Unsupported beta message type {type(msg)}")

        return msg_copy

    if isinstance(msg, dai.SegmentationMask):
        return _copy_segmentation_mask(msg)
    elif isinstance(msg, dai.ImgFrame):
        return _copy_img_frame(msg)
    elif isinstance(msg, (dai.ImgDetection, dai.SpatialImgDetection)):
        return _copy_img_detection(msg)
    elif isinstance(msg, (dai.ImgDetections, dai.SpatialImgDetections)):
        return _copy_img_detections(msg)
    elif isinstance(msg, dai.KeypointsList):
        return _copy_keypoints_list(msg)
    elif isinstance(msg, dai.Point2f):
        return _copy_point2f(msg)
    elif isinstance(
        msg,
        (
            dai.beta.Classifications,
            dai.beta.Clusters,
            dai.beta.Keypoints,
            dai.beta.Lines,
            dai.beta.Map2D,
            dai.beta.Predictions,
        ),
    ):
        return _copy_beta_message(msg)
    else:
        # TODO: define logic for copying other message types
        raise TypeError(f"Copying of message type {type(msg)} is not supported.")
