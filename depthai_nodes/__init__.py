"""Host nodes, neural network parsers, and message helpers for DepthAI v3.

Use ``depthai_nodes.node`` to build pipeline nodes, ``depthai_nodes.message`` for custom
containers and native message creators, and ``depthai_nodes.runtime`` for runtime
integrations. Parser helpers select native DepthAI parsers by default; use
``HostParsingNeuralNetwork`` for the Python implementations.
"""

try:
    import cv2 as _cv2  # noqa: F401 - validate the application's OpenCV installation
except ModuleNotFoundError as exc:
    if exc.name != "cv2":
        raise
    raise ImportError(
        'depthai-nodes requires OpenCV. Install "depthai-nodes[headless]" or '
        '"depthai-nodes[gui]", or provide your own OpenCV distribution.'
    ) from exc

from .constants import *
from .logging import setup_logging
from .message import *
from .support_plane_store import (
    ActiveSupportPlane as ActiveSupportPlane,
)
from .support_plane_store import (
    SupportPlaneStore as SupportPlaneStore,
)
from .support_plane_store import (
    resolve_support_plane_path as resolve_support_plane_path,
)

__version__ = "0.10.0"


setup_logging()
