import numpy as np
import pytest

from depthai_nodes.node.parsers.utils.fastsam import box_prompt, compute_fastsam_mask


@pytest.mark.parametrize(
    "orig_shape,bbox", [((4, 4), (0, 0, 2, 4)), ((8, 8), (0, 0, 4, 8))]
)
def test_fastsam_box_prompt_accepts_tuple_at_original_and_resized_resolution(
    orig_shape, bbox
):
    masks = np.zeros((2, 4, 4), dtype=np.uint8)
    masks[0, :, :2] = 1
    masks[1, :, 2:] = 1

    selected = box_prompt(masks, bbox, orig_shape)

    np.testing.assert_array_equal(selected, masks[:1])


@pytest.mark.parametrize(
    "prompt,point,point_label,expected_count",
    [
        ("bbox", (36, 36), 1, 1),
        ("point", (36, 36), 1, 1),
        ("point", (36, 36), 0, 0),
        ("point", (0, 0), 1, 0),
    ],
)
def test_fastsam_compute_applies_public_prompt_arguments(
    prompt, point, point_label, expected_count
):
    outputs = [np.zeros((1, 6, size, size), dtype=np.float32) for size in (8, 4, 2)]
    outputs[0][0, :, 4, 4] = [0.5, 0.5, 0.5, 0.5, 1, 1]
    mask_coefficients = [
        np.ones((1, 1, size, size), dtype=np.float32) for size in (8, 4, 2)
    ]

    mask, count = compute_fastsam_mask(
        outputs_values=outputs,
        masks_outputs_values=mask_coefficients,
        protos_output=np.ones((1, 1, 2, 2), dtype=np.float32),
        protos_len=1,
        conf_threshold=0.5,
        n_classes=1,
        iou_threshold=0.45,
        mask_conf=0.5,
        prompt=prompt,
        points=point,
        point_label=point_label,
        bbox=(32, 32, 40, 40),
    )

    expected = np.full((64, 64), 255, dtype=np.uint8)
    if expected_count:
        expected[32:40, 32:40] = 0
    assert count == expected_count
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, expected)
