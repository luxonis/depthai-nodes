import numpy as np
import pytest

from depthai_nodes.node.parsers.utils.bbox_format_converters import (
    rotated_bbox_to_corners,
)

# Center and size are chosen so the int() truncation in the function is
# not affected by floating point noise (x.5 coordinates).
CX, CY, W, H = 100.5, 100.5, 40.0, 20.0


def _as_set(corners: np.ndarray) -> set:
    return {tuple(int(v) for v in corner) for corner in corners}


def test_rotated_bbox_to_corners_zero_rotation() -> None:
    corners = rotated_bbox_to_corners(CX, CY, W, H, 0.0)

    np.testing.assert_array_equal(corners, [[80, 110], [80, 90], [120, 90], [120, 110]])


def test_rotated_bbox_to_corners_90_degrees_swaps_width_and_height() -> None:
    corners = rotated_bbox_to_corners(CX, CY, W, H, 90.0)

    np.testing.assert_array_equal(corners, [[90, 80], [110, 80], [110, 120], [90, 120]])
    assert np.ptp(corners[:, 0]) == H
    assert np.ptp(corners[:, 1]) == W


def test_rotated_bbox_to_corners_minus_90_degrees_swaps_width_and_height() -> None:
    corners = rotated_bbox_to_corners(CX, CY, W, H, -90.0)

    np.testing.assert_array_equal(corners, [[110, 120], [90, 120], [90, 80], [110, 80]])
    assert np.ptp(corners[:, 0]) == H
    assert np.ptp(corners[:, 1]) == W


def test_rotated_bbox_to_corners_180_degrees_matches_axis_aligned_box() -> None:
    corners = rotated_bbox_to_corners(CX, CY, W, H, 180.0)

    assert _as_set(corners) == _as_set(rotated_bbox_to_corners(CX, CY, W, H, 0.0))


def test_rotated_bbox_to_corners_45_degrees_uses_degrees() -> None:
    corners = rotated_bbox_to_corners(CX, CY, W, H, 45.0)

    np.testing.assert_array_equal(corners, [[79, 93], [93, 79], [121, 107], [107, 121]])


@pytest.mark.parametrize("rotation", [361.0, -361.0])
def test_rotated_bbox_to_corners_rejects_out_of_range_rotation(
    rotation: float,
) -> None:
    with pytest.raises(ValueError, match="between -360 and 360"):
        rotated_bbox_to_corners(CX, CY, W, H, rotation)
