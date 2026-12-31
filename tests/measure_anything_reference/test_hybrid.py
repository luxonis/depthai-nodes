"""Synthetic regressions for the bundled implementation and configuration.

These fixtures check behavior and callback ownership; they are not dataset accuracy or
performance evidence.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from depthai_nodes.algorithms.measure_anything import create_components, implementation
from depthai_nodes.algorithms.measure_anything.implementation.scene import (
    CameraDomain,
    CameraView,
    PointCloud,
    Scene,
    Segment,
    SupportPlane,
)

SETTINGS = Path(implementation.__file__).with_name("scoped-settings.json")
PLANE = SupportPlane((0.0, -1.0, 0.0), 210.0, "scene")
PARCEL = ((-90, 100, 520), (90, 210, 675))


def render_scene(boxes=(), *, depth_right_edge=None, blank_views=(), height=300):
    width = 400
    fx, fy, cx, cy = 300.0, 300.0, 199.5, 149.5
    v, u = np.indices((height, width))
    rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1)
    intrinsics = ((fx, 0, cx), (0, fy, cy), (0, 0, 1))
    views = []
    for role, camera_x in (("color", 0), ("left", -15), ("right", 15)):
        origin = np.array([camera_x, 0, 0])
        floor_z = PLANE.offset_mm / rays[:, :, 1]
        depth = np.where((floor_z > 0) & (floor_z <= 1400), floor_z, np.inf)
        owners = np.full((height, width), -1)
        for index, (low, high) in enumerate(boxes):
            bounds = (np.asarray([low, high])[:, None, None, :] - origin) / rays
            enter = bounds.min(axis=0).max(axis=-1)
            leave = bounds.max(axis=0).min(axis=-1)
            visible = (enter > 0) & (enter <= leave) & (enter < depth)
            depth[visible] = enter[visible]
            owners[visible] = index

        image = np.where(owners < 0, 35, 185 - 60 * owners).astype(np.uint8)
        if role in blank_views:
            image.fill(35)
        transform = (
            (1, 0, 0, -camera_x),
            (0, 1, 0, 0),
            (0, 0, 1, 0),
            (0, 0, 0, 1),
        )
        if role == "color":
            image = np.repeat(image[:, :, None], 3, axis=2)
            retained = np.isfinite(depth)
            if depth_right_edge is not None:
                retained &= (owners != 0) | (u < depth_right_edge)
            cloud = PointCloud(
                (depth[retained, None] * rays[retained] + origin).astype(np.float32),
                "scene",
            )
            parcel = Segment(np.flatnonzero(owners[retained] == 0).astype(np.int32))
        views.append(CameraView(role, image, intrinsics, "none", (), transform))
    return Scene(cloud, PLANE, tuple(views)), parcel


def render_topdown(rectangles, *, contrast, background_depth, scale=1):
    image_size = 260 * scale
    focal = 500.0 * scale
    center = (image_size - 1) / 2
    intrinsics = ((focal, 0, center), (0, focal, center), (0, 0, 1))
    v, u = np.indices((image_size, image_size))
    rays = np.stack(
        ((u - center) / focal, (v - center) / focal, np.ones_like(u)), axis=-1
    )
    views = []
    for role, camera_x in (("color", 0), ("left", -15), ("right", 15)):
        top = rays[:, :, :2] * 890 + np.array([camera_x, 0])
        parcel = np.zeros(u.shape, dtype=bool)
        for (x0, y0), (x1, y1) in rectangles:
            parcel |= (
                (top[:, :, 0] >= x0)
                & (top[:, :, 0] <= x1)
                & (top[:, :, 1] >= y0)
                & (top[:, :, 1] <= y1)
            )
        image = np.where(parcel, 35 + contrast, 35).astype(np.uint8)
        if role == "color":
            image = np.repeat(image[:, :, None], 3, axis=2)
            depth = np.where(parcel, 890.0, 1000.0)
            xyz = (rays * depth[:, :, None]).astype(np.float32)
            xyz = xyz.reshape(-1, 3) if background_depth else xyz[parcel]
        transform = ((1, 0, 0, -camera_x), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
        views.append(CameraView(role, image, intrinsics, "none", (), transform))
    plane = SupportPlane((0, 0, -1), 1000.0, "scene")
    return Scene(PointCloud(xyz, "scene"), plane, tuple(views))


def render_topdown_dropout(
    *, gap_start_x=43, gap_half_height=20, scale=1, crop_width=None
):
    scene = render_topdown(
        (((-110, -80), (110, 80)),), contrast=150, background_depth=False, scale=scale
    )
    x, y, _ = scene.cloud.xyz_mm.T
    dropout = (x > gap_start_x) & (np.abs(y) < gap_half_height)
    if crop_width is not None:
        scene = replace(
            scene,
            views=tuple(
                replace(view, image=view.image[:, :crop_width]) for view in scene.views
            ),
        )
    return replace(
        scene, cloud=PointCloud(scene.cloud.xyz_mm[~dropout], scene.cloud.frame)
    )


def with_depth(scene):
    color = scene.views[0]
    return replace(
        scene,
        depth_view=CameraDomain(
            "depth",
            color.image.shape[1],
            color.image.shape[0],
            color.intrinsics,
            color.distortion_model,
            color.distortion_coefficients,
            color.scene_to_camera_mm,
        ),
    )


def weak_scene():
    return with_depth(
        render_topdown([((-110, -80), (110, 80))], contrast=12, background_depth=True)
    )


def test_hybrid_matches_reference_geometries():
    import hashlib
    from dataclasses import asdict

    from depthai_nodes.algorithms.measure_anything import ALGORITHM_ID

    record = (
        Path(__file__).resolve().parents[2] / "docs/measure-anything/comparison.json"
    )
    data = json.loads(record.read_bytes())
    assert data["candidate"] == ALGORITHM_ID
    one = render_scene((PARCEL,))[0]
    cases = dict(
        floor=render_scene()[0],
        one=one,
        two=render_topdown(
            [((-180, -95), (-30, 95)), ((30, -95), (180, 95))],
            contrast=160,
            background_depth=True,
        ),
        dropout=render_topdown_dropout(),
        edge=render_topdown_dropout(crop_width=156),
        blank=render_scene((PARCEL,), blank_views=("color", "left", "right"))[0],
        weak=weak_scene(),
        calibrated=with_depth(one),
        repeat=one,
    )
    callbacks = create_components()
    for key, scene in cases.items():
        expected = data["matched"][key]
        results = callbacks.find_candidates(scene)
        assert len(results) == len(expected)
        for actual, ref in zip(results, expected):
            assert actual.decision == ref["decision"]
            rows = actual.segment.point_indices
            assert len(rows) == ref["points"]
            assert hashlib.sha256(rows.tobytes()).hexdigest() == ref["indices_sha256"]
            if actual.decision == "eligible":
                cloud = PointCloud(scene.cloud.xyz_mm[rows], scene.cloud.frame)
                box = callbacks.measure(cloud, scene.plane)
                reference = ref["box"]
                if reference is None:
                    assert box is None
                else:
                    assert box is not None
                    for field, value in asdict(box).items():
                        # Allow minor float32 BLAS rounding across Accelerate and OpenBLAS.
                        np.testing.assert_allclose(
                            value,
                            reference[field],
                            atol=1e-4,
                            rtol=0,
                            err_msg=f"{key}.{field}",
                        )


def test_measure_is_invariant_to_rigid_transform():
    scene, parcel = render_scene((PARCEL,))
    callbacks = create_components()
    cloud = PointCloud(scene.cloud.xyz_mm[parcel.point_indices], scene.cloud.frame)
    base = callbacks.measure(cloud, scene.plane)
    assert base is not None

    angle = 0.73
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shift = np.array([140.0, -85.0, 220.0], dtype=np.float64)
    moved_xyz = (cloud.xyz_mm.astype(np.float64) @ rot.T + shift).astype(np.float32)
    normal = rot @ np.asarray(scene.plane.normal, dtype=np.float64)
    offset = float(scene.plane.offset_mm - np.dot(normal, shift))
    moved_plane = SupportPlane(
        tuple(float(v) for v in normal), offset, scene.plane.frame
    )
    moved = callbacks.measure(PointCloud(moved_xyz, cloud.frame), moved_plane)
    assert moved is not None
    np.testing.assert_allclose(
        [moved.length_mm, moved.width_mm, moved.height_mm],
        [base.length_mm, base.width_mm, base.height_mm],
        atol=0.5,
        rtol=0,
    )
