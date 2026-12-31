"""Send detector inputs and results through fixed-size shared memory slots.

Pipes carry control messages and descriptors. Numerical arrays stay in shared memory.
"""

import json
import os
import struct
import sys
from dataclasses import asdict, replace

import numpy as np

from depthai_nodes.algorithms import measure_anything as algorithm
from depthai_nodes.algorithms.measure_anything.implementation.scene import CameraDomain

CAPACITY = 15 * 1024**2
MAX_MESSAGE = 64 * 1024
MAX_CANDIDATES = 512


def send(connection, value):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_MESSAGE:
        raise ValueError("worker descriptor capacity exceeded")
    connection.send_bytes(data)


def receive(connection):
    return json.loads(connection.recv_bytes(MAX_MESSAGE))


def aligned(value):
    return (value + 63) & ~63


def descriptor(offset, array):
    return [offset, list(array.shape), array.dtype.str]


def load(memory, desc, dtype, ndim, *, lower=0, upper=CAPACITY):
    if not isinstance(desc, list) or len(desc) != 3:
        raise ValueError("malformed array descriptor")
    offset, shape, kind = desc
    if (
        type(offset) not in (int,)
        or offset < lower
        or offset % 64
        or not isinstance(shape, list)
        or len(shape) != ndim
        or any(type(n) not in (int,) or n < 0 or n > CAPACITY for n in shape)
        or kind != np.dtype(dtype).str
    ):
        raise ValueError("invalid array layout")
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    if offset + size > min(len(memory), upper):
        raise ValueError("array capacity exceeded")
    array = np.ndarray(shape, dtype=dtype, buffer=memory, offset=offset)
    array.flags.writeable = False
    return array, aligned(offset + size)


def validate_candidates(candidates, xyz, *, region=None):
    """Validate all proposals before filtering or overwriting any input pixels."""
    if not isinstance(candidates, list):
        raise ValueError("find_candidates must return a bounded list")
    for candidate in candidates:
        if not isinstance(candidate, algorithm.CandidateResult) or not isinstance(
            candidate.segment, algorithm.Segment
        ):
            raise ValueError("Invalid candidate result")
        indices = candidate.segment.point_indices
        if (
            not isinstance(indices, np.ndarray)
            or indices.ndim != 1
            or indices.dtype != np.int32
            or indices.size == 0
            or indices.min() < 0
            or indices.max() >= len(xyz)
            or (
                not np.all(indices[1:] > indices[:-1])
                and np.unique(indices).size != indices.size
            )
            or candidate.decision
            not in ("eligible", "background", "partially_visible", "uncertain")
            or (region is not None and np.may_share_memory(indices, region))
        ):
            raise ValueError("Invalid candidate segment indices or decision")
    return candidates


def pack_scene(memory, scene):
    arrays = [scene.cloud.xyz_mm, *(v.image for v in scene.views)]
    if len(arrays) != 4:
        raise ValueError("expected three camera views")
    offset, descriptions = 0, []
    # Check that the entire scene fits before writing to the slot.
    for index, array in enumerate(arrays):
        dtype, ndim = (
            (np.float32, 2) if index == 0 else (np.uint8, 3 if index == 1 else 2)
        )
        if array.dtype != dtype or array.ndim != ndim:
            raise ValueError("invalid scene array")
        descriptions.append(descriptor(offset, array))
        offset = aligned(offset + array.nbytes)
    if offset > len(memory):
        raise ValueError("scene capacity exceeded")
    wire = dict(
        arrays=descriptions,
        depth=asdict(scene.depth_view) if scene.depth_view is not None else None,
        frame=scene.cloud.frame,
        plane=[scene.plane.normal, scene.plane.offset_mm, scene.plane.frame],
        views=[
            dict(
                role=v.role,
                intrinsics=v.intrinsics,
                distortion_model=v.distortion_model,
                distortion_coefficients=v.distortion_coefficients,
                scene_to_camera_mm=v.scene_to_camera_mm,
            )
            for v in scene.views
        ],
    )
    offset = 0
    retained_cloud = None
    image_start = 0
    for index, (source, desc) in enumerate(zip(arrays, descriptions)):
        target = np.ndarray(
            source.shape, dtype=source.dtype, buffer=memory, offset=desc[0]
        )
        target[:] = source
        target.flags.writeable = False
        if index == 0:
            retained_cloud = algorithm.PointCloud(target, scene.cloud.frame)
            image_start = aligned(desc[0] + source.nbytes)
    assert retained_cloud is not None
    return wire, replace(scene, views=(), cloud=retained_cloud), image_start


def _check_calibration(data, role):
    k, pose = np.asarray(data["intrinsics"]), np.asarray(data["scene_to_camera_mm"])
    coefficients = np.asarray(data["distortion_coefficients"])
    if (
        data["role"] != role
        or k.shape != (3, 3)
        or pose.shape != (4, 4)
        or coefficients.ndim != 1
        or len(coefficients) > 14
        or not all(np.isfinite(a).all() for a in (k, pose, coefficients))
    ):
        raise ValueError("invalid numerical calibration")


def unpack_scene(memory, wire, *, check_values=True):
    if not isinstance(wire, dict) or set(wire) != {
        "arrays",
        "frame",
        "plane",
        "views",
        "depth",
    }:
        raise ValueError("malformed scene")
    if len(wire["arrays"]) != 4 or len(wire["views"]) != 3:
        raise ValueError("invalid scene view count")
    xyz, offset = load(memory, wire["arrays"][0], np.float32, 2)
    if wire["arrays"][0][0] != 0 or xyz.shape[1:] != (3,):
        raise ValueError("invalid XYZ layout")
    image_start = offset
    views = []
    for index, (role, data) in enumerate(
        zip(("color", "left", "right"), wire["views"])
    ):
        desc = wire["arrays"][index + 1]
        if desc[0] != offset:
            raise ValueError("overlapping or gapped scene regions")
        image, offset = load(memory, desc, np.uint8, 3 if index == 0 else 2)
        if not all(image.shape) or (index == 0 and image.shape[2] != 3):
            raise ValueError("invalid image grid")
        _check_calibration(data, role)
        views.append(algorithm.CameraView(image=image, **data))
    depth = wire["depth"]
    if depth is not None:
        _check_calibration(depth, "depth")
        if any(
            type(depth[k]) not in (int,) or depth[k] <= 0 for k in ("width", "height")
        ):
            raise ValueError("invalid depth grid")
        depth = CameraDomain(**depth)
    normal, distance, frame = wire["plane"]
    normal = np.asarray(normal)
    if (
        normal.shape != (3,)
        or not np.isfinite(normal).all()
        or not np.isfinite(distance)
        or not np.isclose(np.linalg.norm(normal), 1)
        or not isinstance(frame, str)
        or frame != wire["frame"]
        or len(frame) > 512
        or (check_values and not np.isfinite(xyz).all())
    ):
        raise ValueError("invalid plane or cloud")
    return algorithm.Scene(
        algorithm.PointCloud(xyz, frame),
        algorithm.SupportPlane(tuple(normal), distance, frame),
        tuple(views),
        depth,
    ), image_start


def pack_results(memory, candidates, xyz, image_start):
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError("result descriptor capacity exceeded")
    validate_candidates(candidates, xyz, region=np.frombuffer(memory, np.uint8))
    offset, rows = image_start, []
    for candidate in candidates:
        indices = candidate.segment.point_indices
        rows.append([candidate.decision, descriptor(offset, indices)])
        offset = aligned(offset + indices.nbytes)
    if offset > len(memory):
        raise ValueError("result capacity exceeded")
    # Check the descriptor size before reusing the image space.
    if len(json.dumps(rows)) > MAX_MESSAGE // 2:
        raise ValueError("result descriptor capacity exceeded")
    for candidate, (_, desc) in zip(candidates, rows):
        target, _ = load(memory, desc, np.int32, 1, lower=image_start)
        target.flags.writeable = True
        target[:] = candidate.segment.point_indices
    return rows


def unpack_results(memory, rows, xyz, image_start):
    if not isinstance(rows, list) or len(rows) > MAX_CANDIDATES:
        raise ValueError("malformed result list")
    offset, results = image_start, []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or row[1][0] != offset:
            raise ValueError("malformed or overlapping result")
        indices, offset = load(memory, row[1], np.int32, 1, lower=image_start)
        results.append(algorithm.CandidateResult(algorithm.Segment(indices), row[0]))
    return validate_candidates(results, xyz)


class Receiver:
    """Read small ``send_bytes`` messages a piece at a time.

    ``recv_bytes()`` can block after ``poll()`` if the worker has written only part
    of the message. The supervisor reads the POSIX pipe only when it is readable
    and buffers at most one checked descriptor so it can still check deadlines.
    """

    def __init__(self, connection):
        self.connection = connection
        self.buffer = bytearray()
        self.length = None

    def try_receive(self):
        if sys.platform == "win32":
            if self.connection.poll():
                return True, receive(self.connection)
            return False, None
        fd = self.connection.fileno()
        while self.connection.poll(0):
            target = 4 if self.length is None else 4 + self.length
            block = os.read(fd, target - len(self.buffer))
            if not block:
                raise EOFError("worker connection closed")
            self.buffer.extend(block)
            if self.length is None and len(self.buffer) == 4:
                self.length = struct.unpack("!i", self.buffer)[0]
                if not 0 < self.length <= MAX_MESSAGE:
                    raise ValueError("worker message capacity exceeded")
            if self.length is not None and len(self.buffer) == 4 + self.length:
                data = json.loads(self.buffer[4:])
                self.buffer.clear()
                self.length = None
                return True, data
        return False, None
