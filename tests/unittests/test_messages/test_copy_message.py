import inspect
from collections.abc import Callable

import depthai as dai
import numpy as np
import pytest

from depthai_nodes.message.utils import copy_message
from tests.utils.messages import creators as message_creators

ATTRS_TO_IGNORE = [
    "Type",  # dai.ImgFrame attribute
    "Fsync",  # dai.ImgFrame attribute
]


def equal_attributes(obj1, obj2):
    if type(obj1) is not type(obj2):
        return False
    if np.isscalar(obj1):
        # int, float, str, bool, bytes, np.int32, np.float64, np.bool_, etc.
        return obj1 == obj2
    elif hasattr(type(obj1), "__members__"):
        # pybind11 enum value; its members are reachable as attributes of each
        # value (e.g. Fsync.INPUT.INPUT...), so walking them never terminates
        return obj1 == obj2
    elif isinstance(obj1, np.ndarray):
        return np.array_equal(obj1, obj2)
    elif isinstance(obj1, (list, tuple)):
        return len(obj1) == len(obj2) and all(
            equal_attributes(a, b) for a, b in zip(obj1, obj2)
        )
    elif hasattr(obj1, "__dir__"):
        # iterate attributes
        attrs = [
            attr
            for attr in dir(obj1)
            if attr not in ATTRS_TO_IGNORE  # skip ignored attributes
            and not attr.startswith("_")  # skip private attributes
            and not inspect.ismethod(getattr(obj1, attr, None))  # skip methods
        ]
        return all(
            equal_attributes(getattr(obj1, attr, None), getattr(obj2, attr, None))
            for attr in attrs
        )
    else:
        raise ValueError(f"Unsupported attribute type: {type(obj1)}")


@pytest.mark.parametrize(
    "message_creator",
    message_creators.__all__,
)
def test_message_copying(message_creator: tuple[str, Callable]):
    creator_function = getattr(message_creators, message_creator)

    msg = creator_function()
    try:
        msg_copy = copy_message(msg)
        assert isinstance(msg_copy, type(msg))
        assert equal_attributes(msg, msg_copy)
        if hasattr(msg, "getSequenceNum"):
            assert msg.getSequenceNum() == msg_copy.getSequenceNum()
        if hasattr(msg, "getTimestamp"):
            assert msg.getTimestamp() == msg_copy.getTimestamp()
        if hasattr(msg, "getTimestampDevice"):
            assert msg.getTimestampDevice() == msg_copy.getTimestampDevice()
        if hasattr(msg, "getTransformation"):
            assert equal_attributes(
                msg_copy.getTransformation(), msg.getTransformation()
            )  # comparisson of dai.ImgTransformation objects

    except TypeError:  # copying not implemented for all messages
        pass


def test_copy_native_segmentation_mask():
    mask = np.array(
        [
            [0, 1, 255],
            [2, 3, 255],
        ],
        dtype=np.uint8,
    )

    msg = dai.SegmentationMask()
    msg.setCvMask(mask)
    msg.setSequenceNum(123)

    if hasattr(msg, "setLabels"):
        msg.setLabels(["class_0", "class_1", "class_2", "class_3"])

    msg_copy = copy_message(msg)

    assert isinstance(msg_copy, dai.SegmentationMask)
    assert msg_copy is not msg
    assert np.array_equal(msg_copy.getCvMask(), msg.getCvMask())
    assert msg_copy.getCvMask().dtype == np.uint8
    assert msg_copy.getSequenceNum() == msg.getSequenceNum()

    if hasattr(msg, "getLabels"):
        assert msg_copy.getLabels() == msg.getLabels()


def test_copy_spatial_detection_preserves_keypoint_coordinates():
    source = dai.SpatialImgDetection()
    source.setBoundingBox(
        dai.RotatedRect(dai.Point2f(0.5, 0.5), dai.Size2f(0.4, 0.4), 0)
    )
    source.setKeypoints(
        [
            dai.SpatialKeypoint(
                imageCoordinates=dai.Point3f(0.2, 0.3, 0.0),
                spatialCoordinates=dai.Point3f(10.0, 20.0, 30.0),
                confidence=0.9,
                label=2,
                labelName="wrist",
            )
        ]
    )
    source.spatialCoordinates = dai.Point3f(100.0, 200.0, 300.0)

    copied = copy_message(source)

    assert isinstance(copied, dai.SpatialImgDetection)
    assert copied is not source
    keypoint = copied.getKeypoints()[0]
    assert (keypoint.imageCoordinates.x, keypoint.imageCoordinates.y) == pytest.approx(
        (0.2, 0.3)
    )
    assert (
        keypoint.spatialCoordinates.x,
        keypoint.spatialCoordinates.y,
        keypoint.spatialCoordinates.z,
    ) == (10.0, 20.0, 30.0)
    assert keypoint.confidence == pytest.approx(0.9)
    assert keypoint.label == 2
    assert keypoint.labelName == "wrist"
    assert copied.spatialCoordinates.z == 300.0

    keypoint.spatialCoordinates = dai.Point3f(1.0, 2.0, 3.0)
    copied.setKeypoints([keypoint])
    assert source.getKeypoints()[0].spatialCoordinates.z == 30.0
