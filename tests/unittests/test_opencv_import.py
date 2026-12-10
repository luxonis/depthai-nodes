import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "opencv_source, expected_error",
    [
        (None, "depthai-nodes requires OpenCV"),
        (
            "raise ModuleNotFoundError('missing OpenCV dependency', name='numpy')",
            "ModuleNotFoundError: missing OpenCV dependency",
        ),
        (
            "raise ImportError('OpenCV native library failed to load')",
            "ImportError: OpenCV native library failed to load",
        ),
    ],
)
def test_opencv_import_errors(tmp_path, opencv_source, expected_error):
    if opencv_source is not None:
        (tmp_path / "cv2.py").write_text(opencv_source)

    code = (
        f"import sys; sys.path[:0] = [{str(tmp_path)!r}, {str(REPO_ROOT)!r}]; "
        + ("sys.modules['cv2'] = None; " if opencv_source is None else "")
        + "import depthai_nodes"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert expected_error in result.stderr
    if opencv_source is None:
        assert "depthai-nodes[headless]" in result.stderr
        assert "depthai-nodes[gui]" in result.stderr
    else:
        assert "depthai-nodes requires OpenCV" not in result.stderr
