import numpy as np
import pytest

from depthai_nodes.node.parsers.utils.mlsd import compute_mlsd_lines

START = (0.25, 0.25)
END = (0.75, 0.5)


def _encode_line(input_width: int, input_height: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode one line as M-LSD does, in maps at half the model input size."""
    w, h = input_width // 2, input_height // 2
    start = np.array(START) * (w, h)
    end = np.array(END) * (w, h)
    x, y = ((start + end) / 2).astype(int)

    tp_map = np.zeros((1, 9, h, w), dtype=np.float32)
    tp_map[0, 1:5, y, x] = [*(start - (x, y)), *(end - (x, y))]
    heat = np.zeros((1, 1, h, w), dtype=np.float32)
    heat[0, 0, y, x] = 0.9
    return tp_map, heat


@pytest.mark.parametrize(
    ("input_width", "input_height"),
    [(512, 512), (320, 320), (640, 384), (1024, 1024)],
)
def test_lines_are_normalized_for_every_input_size(
    input_width: int, input_height: int
) -> None:
    tp_map, heat = _encode_line(input_width, input_height)

    lines, scores = compute_mlsd_lines(
        tp_map, heat, topk_n=200, score_thr=0.1, dist_thr=20.0
    )

    np.testing.assert_allclose(lines, [[*START, *END]], atol=1e-6)
    np.testing.assert_allclose(scores, [0.9])
