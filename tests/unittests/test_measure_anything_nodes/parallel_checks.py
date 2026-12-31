"""Check worker processes, shared memory and streaming with the installed SDK."""

import errno
import hashlib
import json
import multiprocessing
import os
import sys
import time
import unittest
from dataclasses import asdict, replace
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import depthai as dai
import numpy as np
from checks import PLANE, Source, candidate, messages, metadata, stamp

from depthai_nodes.algorithms import measure_anything as algorithm
from depthai_nodes.node import MeasureAnythingDetector, MeasureAnythingDimensioner
from depthai_nodes.node.measure_anything_detector import runtime, transport
from depthai_nodes.node.measure_anything_detector.runtime import (
    Supervisor,
    manifest_digest,
    settings_digest,
)
from depthai_nodes.node.measure_anything_detector.scene import prepare_scene
from tests.measure_anything_reference.test_hybrid import (
    PARCEL,
    render_scene,
    render_topdown,
    render_topdown_dropout,
    weak_scene,
    with_depth,
)


def wait_for(predicate, timeout=15):
    until = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= until:
            raise AssertionError("Deadline expired")
        time.sleep(0.005)


def controlled_worker(connection, name, identity, *, modes=None):
    """Simulate workers that run slowly, crash or return malformed output."""
    from multiprocessing.shared_memory import SharedMemory

    memory = SharedMemory(name=name)
    try:
        transport.send(
            connection,
            dict(
                kind="ready",
                identity=identity,
                candidate=algorithm.ALGORITHM_ID,
                settings=settings_digest(),
                manifest=manifest_digest(),
                limits=runtime.isolate_threads(),
                pid=os.getpid(),
            ),
        )
        while True:
            request = transport.receive(connection)
            if request is None:
                break
            key = request["identity"]
            mode = (modes or {}).get(key[3], request["scene"]["frame"])
            if mode == "crash":
                os._exit(7)
            if mode == "hang":
                time.sleep(20)
            scene, start = transport.unpack_scene(memory.buf, request["scene"])
            started = time.monotonic_ns()
            time.sleep(0.2 if key[3] % 2 == 0 else 0.7)
            rows = transport.pack_results(
                memory.buf,
                [] if mode == "empty" else [candidate()],
                scene.cloud.xyz_mm,
                start,
            )
            transport.send(
                connection,
                dict(
                    kind="result",
                    identity=(key[:-1] + [-1] if mode == "stale" else key),
                    rows=rows,
                    error=None,
                    started_ns=started,
                    ended_ns=time.monotonic_ns(),
                    pid=os.getpid(),
                ),
            )
            scene = None
    finally:
        memory.close()
        connection.close()


def partial_reply(connection, name, identity):
    import struct

    transport.send(
        connection,
        dict(
            kind="ready",
            identity=identity,
            candidate=algorithm.ALGORITHM_ID,
            settings=settings_digest(),
            manifest=manifest_digest(),
            limits=runtime.isolate_threads(),
            pid=os.getpid(),
        ),
    )
    transport.receive(connection)
    os.write(connection.fileno(), struct.pack("!i", 100) + b"{")
    time.sleep(20)


def bad_ready(connection, name, identity):
    transport.send(connection, {"kind": "ready", "identity": identity})
    connection.close()


def slow_head_worker(connection, name, identity):
    """Run ticket 1 slowly and later tickets quickly to test out-of-order release."""
    from multiprocessing.shared_memory import SharedMemory

    memory = SharedMemory(name=name)
    try:
        transport.send(
            connection,
            dict(
                kind="ready",
                identity=identity,
                candidate=algorithm.ALGORITHM_ID,
                settings=settings_digest(),
                manifest=manifest_digest(),
                limits=runtime.isolate_threads(),
                pid=os.getpid(),
            ),
        )
        while True:
            request = transport.receive(connection)
            if request is None:
                break
            key = request["identity"]
            ticket = key[3]
            scene, start = transport.unpack_scene(memory.buf, request["scene"])
            started = time.monotonic_ns()
            time.sleep(0.8 if ticket == 1 else 0.1)
            rows = transport.pack_results(
                memory.buf,
                [candidate()],
                scene.cloud.xyz_mm,
                start,
            )
            transport.send(
                connection,
                dict(
                    kind="result",
                    identity=key,
                    rows=rows,
                    error=None,
                    started_ns=started,
                    ended_ns=time.monotonic_ns(),
                    pid=os.getpid(),
                ),
            )
            scene = None
    finally:
        memory.close()
        connection.close()


def small_scene(frame=None):
    scene = prepare_scene(*messages(), PLANE)
    if frame:
        scene = replace(
            scene,
            cloud=replace(scene.cloud, frame=frame),
            plane=replace(scene.plane, frame=frame),
        )
    return scene


def cases():
    one = render_scene((PARCEL,))[0]
    return [
        render_scene()[0],
        one,
        render_topdown(
            [((-180, -95), (-30, 95)), ((30, -95), (180, 95))],
            contrast=160,
            background_depth=True,
        ),
        render_topdown_dropout(),
        render_topdown_dropout(crop_width=156),
        render_scene((PARCEL,), blank_views=("color", "left", "right"))[0],
        weak_scene(),
        with_depth(one),
        one,
    ]


def canonical(candidates, scene, components):
    return [
        dict(
            decision=r.decision,
            indices=hashlib.sha256(r.segment.point_indices.tobytes()).hexdigest(),
            box=asdict(
                components.measure(
                    algorithm.PointCloud(
                        np.take(scene.cloud.xyz_mm, r.segment.point_indices, axis=0),
                        scene.cloud.frame,
                    ),
                    scene.plane,
                )
            )
            if r.decision == "eligible"
            else None,
        )
        for r in candidates
    ]


class TransportTests(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "POSIX file descriptors")
    def test_partial_high_descriptor(self):
        import fcntl
        import resource
        import struct
        from multiprocessing.connection import Connection

        if resource.getrlimit(resource.RLIMIT_NOFILE)[0] <= 1024:
            self.skipTest("Descriptor limit too low")
        reader, writer = multiprocessing.Pipe()
        with reader, writer, Connection(
            fcntl.fcntl(reader.fileno(), fcntl.F_DUPFD, 1024)
        ) as high:
            receiver = transport.Receiver(high)
            os.write(writer.fileno(), struct.pack("!i", 2) + b"{")
            self.assertEqual(receiver.try_receive(), (False, None))
            os.write(writer.fileno(), b"}")
            self.assertEqual(receiver.try_receive(), (True, {}))

    def test_checked_layout_aliases_overflows_and_unsorted_indices(self):
        memory = bytearray(transport.CAPACITY)
        scene = small_scene()
        wire, retained, start = transport.pack_scene(memory, scene)
        decoded, actual_start = transport.unpack_scene(memory, wire)
        self.assertEqual(start, actual_start)
        self.assertEqual(scene.depth_view, decoded.depth_view)
        self.assertEqual(
            (decoded.depth_view.width, decoded.depth_view.height), (32, 24)
        )
        for key, value in [("role", "color"), ("height", 0), ("width", True)]:
            bad = json.loads(json.dumps(wire))
            bad["depth"][key] = value
            with self.assertRaises(ValueError):
                transport.unpack_scene(memory, bad)
        self.assertFalse(decoded.cloud.xyz_mm.flags.writeable)
        for original, actual in zip(scene.views, decoded.views):
            np.testing.assert_array_equal(original.image, actual.image)
        for malformed in (
            [1, [2, 3], "<f4"],
            [0, [2**40, 3], "<f4"],
            [0, [2, 3], "<i4"],
        ):
            with self.assertRaises(ValueError):
                transport.load(memory, malformed, np.float32, 2)
        malformed = json.loads(json.dumps(wire))
        malformed["arrays"][1][0] = 0
        with self.assertRaises(ValueError):
            transport.unpack_scene(memory, malformed)
        alias = np.ndarray((2,), np.int32, buffer=memory, offset=start)
        alias[:] = [2, 0]
        with self.assertRaises(ValueError):
            transport.pack_results(
                memory,
                [algorithm.CandidateResult(algorithm.Segment(alias), "uncertain")],
                retained.cloud.xyz_mm,
                start,
            )
        for rows in ([0, 0], [3], []):
            with self.assertRaises(ValueError):
                transport.pack_results(
                    memory, [candidate(rows, "uncertain")], retained.cloud.xyz_mm, start
                )
        with self.assertRaises(ValueError):
            transport.pack_scene(bytearray(64), scene)
        with self.assertRaises(ValueError):
            transport.pack_results(
                memory, [candidate()], retained.cloud.xyz_mm, len(memory) - 64 + 64
            )
        rows = transport.pack_results(
            memory, [candidate()], retained.cloud.xyz_mm, start
        )
        result = transport.unpack_results(memory, rows, retained.cloud.xyz_mm, start)
        np.testing.assert_array_equal(result[0].segment.point_indices, [2, 0])


class RuntimeTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Linux tmpfs")
    def test_reservation_failure_before_writes_or_spawn(self):
        pool = Supervisor(2)
        with patch.object(runtime, "SharedMemory") as memory, patch.object(
            os, "posix_fallocate", side_effect=[None, OSError(errno.ENOSPC, "full")]
        ) as allocate, patch.object(pool, "_spawn") as spawn:
            slots = [unittest.mock.MagicMock(_fd=i) for i in (21, 22)]
            memory.side_effect = slots
            with self.assertRaises(OSError) as exc:
                pool.start()
            self.assertEqual(exc.exception.errno, errno.ENOSPC)
            self.assertEqual(allocate.call_count, 2)
            spawn.assert_not_called()
            for slot in slots:
                slot.buf.__setitem__.assert_not_called()
                slot.close.assert_called_once()
                slot.unlink.assert_called_once()
            self.assertTrue(pool.closed)

    def test_worker_must_verify_both_numeric_backends(self):
        self.assertFalse(runtime.verified_limits({"opencv": 1}))
        self.assertFalse(runtime.verified_limits({"opencv": 1, "numpy:openblas": 1}))
        self.assertFalse(
            runtime.verified_limits(
                {"opencv": 1, "numpy:accelerate": 1, "scipy:accelerate": 0}
            )
        )

    @unittest.skipUnless(sys.platform == "darwin", "Accelerate")
    def test_accelerate_limit_is_local_to_spawned_worker(self):
        import ctypes

        blas = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        if not hasattr(blas, "BLASGetThreading"):
            self.skipTest("Accelerate thread API requires macOS 15")
        before = blas.BLASGetThreading()
        pool = Supervisor(1)
        with self.assertLogs(runtime.logger, level="DEBUG") as records:
            try:
                pool.start()
            finally:
                pool.close()
        if (
            np.__config__.CONFIG["Build Dependencies"]["blas"]["name"].lower()
            == "accelerate"
        ):
            self.assertIn("'numpy:accelerate': 1", " ".join(records.output))
        self.assertEqual(blas.BLASGetThreading(), before)

    def test_actual_overlap_reversed_completions_slot_ownership_and_bounds(self):
        before = set(p.pid for p in multiprocessing.active_children())
        pool = Supervisor(2, entrypoint=controlled_worker).start()
        names = [s.memory.name for s in pool.slots]
        try:
            one = pool.submit(1, 1, small_scene())
            two = pool.submit(2, 1, small_scene())

            def both():
                pool.poll()
                return one.done and two.done

            wait_for(both)
            self.assertIsNone(pool.idle)
            self.assertLess(two.timing["ended_ns"], one.timing["ended_ns"])
            self.assertLess(
                max(one.timing["started_ns"], two.timing["started_ns"]),
                min(one.timing["ended_ns"], two.timing["ended_ns"]),
            )
            self.assertNotEqual(one.timing["pid"], two.timing["pid"])
            with self.assertRaises(RuntimeError):
                pool.submit(3, 1, small_scene())
            owned = np.take(
                one.scene.cloud.xyz_mm, one.candidates[0].segment.point_indices, axis=0
            )
            expected = owned.copy()
            pool.release(one)
            for ticket in range(3, 9):
                job = pool.submit(ticket, 2, small_scene())
                wait_for(lambda pool=pool, job=job: (pool.poll(), job.done)[1])
                pool.release(job)
            np.testing.assert_array_equal(owned, expected)
            pool.release(two)
            print("OVERLAP", one.timing, two.timing, flush=True)
        finally:
            pool.close()
        self.assertEqual(set(p.pid for p in multiprocessing.active_children()), before)
        from multiprocessing.shared_memory import SharedMemory

        for name in names:
            with self.assertRaises(FileNotFoundError):
                SharedMemory(name=name)

    def test_death_timeout_stale_recovery_and_fatal(self):
        for mode in ("crash", "hang", "stale"):
            with self.subTest(mode=mode):
                pool = Supervisor(
                    2, entrypoint=controlled_worker, job_timeout=1.0, recovery_limit=1
                ).start()
                try:
                    job = pool.submit(1, 1, small_scene(mode))
                    wait_for(lambda pool=pool, job=job: (pool.poll(), job.done)[1])
                    self.assertTrue(job.error)
                    pool.release(job)
                    wait_for(
                        lambda pool=pool: (
                            pool.poll(),
                            all(slot.ready for slot in pool.slots),
                        )[1]
                    )
                    good = pool.submit(2, 1, small_scene())
                    wait_for(lambda pool=pool, good=good: (pool.poll(), good.done)[1])
                    self.assertIsNone(good.error)
                    pool.release(good)
                    bad = pool.submit(3, 2, small_scene(mode))
                    wait_for(lambda pool=pool, bad=bad: (pool.poll(), bad.done)[1])
                    self.assertIsNotNone(pool.fatal)
                finally:
                    pool.close()

    @unittest.skipIf(os.name == "nt", "Windows uses message-mode pipes")
    def test_partial_reply_does_not_block_deadline(self):
        pool = Supervisor(
            2, entrypoint=partial_reply, job_timeout=0.3, recovery_limit=0
        ).start()
        try:
            job = pool.submit(1, 1, small_scene())
            started = time.monotonic()
            wait_for(lambda: (pool.poll(), job.done)[1], timeout=3)
            self.assertLess(time.monotonic() - started, 2)
            self.assertIsNotNone(pool.fatal)
        finally:
            pool.close()

    def test_pipeline_stop_during_startup_releases_every_slot(self):
        pool = Supervisor(2, running=lambda: False).start()
        self.assertTrue(pool.closed)
        self.assertIsNone(pool.fatal)
        for slot in pool.slots:
            self.assertIsNone(slot.process)
            self.assertIsNone(slot.connection)
            with self.assertRaises(FileNotFoundError):
                runtime.SharedMemory(name=slot.memory.name)

    def test_partial_startup_two_instances_and_cancel(self):
        pool = Supervisor(2, entrypoint=bad_ready)
        with self.assertRaises(RuntimeError):
            pool.start()
        self.assertTrue(pool.closed)
        stale = Supervisor(2, entrypoint=controlled_worker)
        stale.manifest = "0" * 64
        with self.assertRaises(RuntimeError):
            stale.start()
        self.assertTrue(stale.closed)
        pools = [Supervisor(2, entrypoint=controlled_worker).start() for _ in range(2)]
        try:
            self.assertNotEqual(pools[0].instance, pools[1].instance)
            for pool in pools:
                pool.submit(1, 1, small_scene("hang"))
        finally:
            for pool in pools:
                pool.close()
        self.assertTrue(all(p.counters["cancelled"] == 1 for p in pools))

    def test_exact_serial_parity_and_repeated_slots(self):
        scenes = cases()
        components = algorithm.create_components()
        control = [
            canonical(components.find_candidates(s), s, components) for s in scenes
        ]
        pool = Supervisor(3).start()
        try:
            pending = []
            for start in range(0, len(scenes) * 2, 3):
                for index in range(start, min(start + 3, len(scenes) * 2)):
                    s = scenes[index % len(scenes)]
                    pending.append((index, pool.submit(index + 1, 1, s)))
                wait_for(lambda: (pool.poll(), all(j.done for _, j in pending))[1])
                for index, job in pending:
                    self.assertIsNone(job.error, job.error)
                    actual = canonical(job.candidates, job.scene, components)
                    self.assertEqual(actual, control[index % len(scenes)])
                    pool.release(job)
                pending.clear()
        finally:
            pool.close()
        print(
            "EXACT_PARITY",
            algorithm.ALGORITHM_ID,
            len(scenes) * 2,
            "matched frames",
            flush=True,
        )


class StreamingTests(unittest.TestCase):
    def test_shared_memory_startup_failure_survives_sdk_thread(self):
        shared_memory = runtime.SharedMemory
        allocated_names = []

        def allocate(*args, **kwargs):
            if allocated_names:
                raise OSError(errno.ENOSPC, "injected shared memory exhaustion")
            slot = shared_memory(*args, **kwargs)
            allocated_names.append(slot.name)
            return slot

        with (
            patch.object(runtime, "SharedMemory", side_effect=allocate),
            patch.object(Supervisor, "_spawn") as spawn,
            dai.Pipeline(False) as p,
        ):
            source = p.create(Source)
            detector = p.create(MeasureAnythingDetector).build(
                *source.outputs, PLANE, numWorkers=2
            )
            p.start()
            wait_for(lambda: getattr(detector, "streamingError", None) is not None)
            p.stop()
            self.assertFalse(p.isRunning())
            self.assertIn("startup", detector.streamingError)
            self.assertIn(f"[Errno {errno.ENOSPC}]", detector.streamingError)
            self.assertIn("injected shared memory exhaustion", detector.streamingError)
            spawn.assert_not_called()

        self.assertEqual(len(allocated_names), 1)
        with self.assertRaises(FileNotFoundError):
            shared_memory(name=allocated_names[0])

    def test_fatal_worker_preserves_empty_and_failed_frames(self):
        worker = partial(controlled_worker, modes={1: "empty", 2: "crash"})
        with (
            patch.object(
                runtime,
                "Supervisor",
                partial(Supervisor, entrypoint=worker, recovery_limit=0),
            ),
            dai.Pipeline(False) as p,
        ):
            source = p.create(Source)
            detector = p.create(MeasureAnythingDetector).build(
                *source.outputs, PLANE, numWorkers=2
            )
            detected = detector.out.createOutputQueue(maxSize=2, blocking=True)
            p.start()
            for port, message in zip(source.outputs, messages(17)):
                port.send(message)
            empty = detected.get(timedelta(seconds=15))
            self.assertIsNotNone(empty)
            for port, message in zip(source.outputs, messages(29)):
                port.send(message)
            wait_for(lambda: getattr(detector, "streamingError", None) is not None)
            self.assertIn("recovery exhausted", detector.streamingError)
            self.assertTrue(p.isRunning())
            failed = detected.get(timedelta(seconds=5))
            self.assertIsNotNone(failed)
            self.assertEqual(empty.getSequenceNum(), 17)
            self.assertEqual(empty.outcome.value, "success")
            self.assertEqual(empty.items, ())
            self.assertEqual(failed.getSequenceNum(), 29)
            self.assertEqual(failed.outcome.value, "failed")
            self.assertEqual(failed.failure_code, "detection_failed")
            p.stop()
            self.assertFalse(p.isRunning())
        self.assertFalse(multiprocessing.active_children())

    def test_default_counts_direct_reentrancy_and_paused_final_input(self):
        for count in (1, 2, 3, 4):
            with dai.Pipeline(False) as p:
                source = p.create(Source)
                for invalid in (True, 1.0, "2", None):
                    with self.assertRaises(TypeError):
                        p.create(MeasureAnythingDetector).build(
                            *source.outputs, PLANE, numWorkers=invalid
                        )
                for invalid in (0, -1, 5):
                    with self.assertRaises(ValueError):
                        p.create(MeasureAnythingDetector).build(
                            *source.outputs, PLANE, numWorkers=invalid
                        )
                detector = p.create(MeasureAnythingDetector).build(
                    *source.outputs, PLANE, numWorkers=count
                )
                dimensioner = p.create(MeasureAnythingDimensioner).build(detector.out)
                detected = detector.out.createOutputQueue(maxSize=4, blocking=True)
                measured = dimensioner.out.createOutputQueue(maxSize=4, blocking=True)
                detector.process(*messages(99))
                self.assertEqual(detected.get().getSequenceNum(), 99)
                # Direct calls run inline even with spawned workers configured.
                self.assertFalse(multiprocessing.active_children())
                p.start()
                wait_for(lambda detector=detector: detector._execution.locked())
                with self.assertRaises(RuntimeError):
                    detector.process(*messages())
                self.assertEqual(
                    measured.get(timedelta(seconds=5)).getSequenceNum(), 99
                )
                for sequence in (1, 3, 8):
                    for output, message in zip(source.outputs, messages(sequence)):
                        output.send(message)
                for sequence in (1, 3, 8):
                    result = detected.get(timedelta(seconds=15))
                    self.assertIsNotNone(result)
                    self.assertEqual(result.getSequenceNum(), sequence)
                    self.assertEqual(result.outcome.value, "success")
                    self.assertEqual(result.items, ())
                    fit = measured.get(timedelta(seconds=5))
                    self.assertEqual(fit.sources, result.sources)
                p.stop()
            self.assertFalse(multiprocessing.active_children())

    def test_nonempty_streaming_parity_planes_and_owned_arrays(self):
        from depthai_nodes.message import MeasureAnythingDetectorConfig, SupportPlane

        inputs = []
        scenes = cases()
        for sequence, scene in enumerate(scenes, 1):
            cloud = dai.PointCloudData()
            cloud.setPoints(scene.cloud.xyz_mm)
            depth = scene.depth_view
            if depth is None:
                transformation = dai.ImgTransformation()
                transformation.setExtrinsics(metadata().getExtrinsics())
            else:
                transformation = metadata(
                    size=(depth.width, depth.height),
                    intrinsics=depth.intrinsics,
                    pose=np.linalg.inv(depth.scene_to_camera_mm),
                )
            cloud.setTransformation(transformation)
            views = []
            for index, view in enumerate(scene.views):
                image = dai.ImgFrame()
                image.setType(
                    dai.ImgFrame.Type.BGR888i if index == 0 else dai.ImgFrame.Type.GRAY8
                )
                image.setFrame(view.image[:, :, ::-1] if index == 0 else view.image)
                image.setWidth(view.image.shape[1])
                image.setHeight(view.image.shape[0])
                image.setTransformation(
                    metadata(
                        size=(view.image.shape[1], view.image.shape[0]),
                        pose=np.linalg.inv(view.scene_to_camera_mm),
                        intrinsics=view.intrinsics,
                    )
                )
                views.append(image)
            inputs.append(
                (
                    tuple(stamp(m, sequence) for m in (cloud, *views)),
                    SupportPlane(
                        normal=scene.plane.normal, offset_mm=scene.plane.offset_mm
                    ),
                )
            )
        components = algorithm.create_components()
        for (group, plane), original in zip(inputs, scenes):
            decoded = prepare_scene(*group, plane)
            if original.depth_view is None:
                self.assertIsNone(decoded.depth_view)
            else:
                self.assertEqual(
                    decoded.depth_view.intrinsics, original.depth_view.intrinsics
                )
                self.assertEqual(
                    (decoded.depth_view.width, decoded.depth_view.height),
                    (original.depth_view.width, original.depth_view.height),
                )
            self.assertEqual(
                canonical(components.find_candidates(decoded), decoded, components),
                canonical(components.find_candidates(original), original, components),
            )
        controls = []
        for count in (1, 3):
            with dai.Pipeline(False) as p:
                source = p.create(Source)
                detector = p.create(MeasureAnythingDetector).build(
                    *source.outputs, numWorkers=count
                )
                dimensioner = p.create(MeasureAnythingDimensioner).build(detector.out)
                detected = detector.out.createOutputQueue(maxSize=4, blocking=True)
                measured = dimensioner.out.createOutputQueue(maxSize=4, blocking=True)
                config = detector.inputConfig.createInputQueue(blocking=True)
                p.start()
                results = []
                retained = []
                for sequence, (messages_, plane) in enumerate(inputs, 1):
                    config.send(MeasureAnythingDetectorConfig(supportPlane=plane))
                    wait_for(
                        lambda detector=detector: detector.inputConfig.getSize() == 1
                    )
                    for port, message in zip(source.outputs, messages_):
                        port.send(message)
                    result = detected.get(timedelta(seconds=15))
                    fit = measured.get(timedelta(seconds=10))
                    self.assertIsNotNone(result)
                    self.assertIsNotNone(fit)
                    self.assertEqual(result.outcome.value, "success")
                    self.assertEqual(fit.outcome.value, "success")
                    self.assertEqual(result.getSequenceNum(), sequence)
                    self.assertEqual(result.plane, plane)
                    for item in result.items:
                        self.assertFalse(item.xyz_mm.flags.writeable)
                        retained.append((item.xyz_mm, item.xyz_mm.copy()))
                    results.append((result, fit))
                p.stop()
                for array, expected in retained:
                    np.testing.assert_array_equal(array, expected)
            if count == 1:
                controls = results
            else:
                for (control, cf), (parallel, pf) in zip(controls, results):
                    self.assertEqual(control.sources, parallel.sources)
                    self.assertEqual(control.decisions, parallel.decisions)
                    self.assertEqual(control.frame, parallel.frame)
                    self.assertEqual(control.plane, parallel.plane)
                    self.assertEqual(len(cf.items), len(pf.items))
                    for fit_a, fit_b in zip(cf.items, pf.items):
                        self.assertEqual(fit_a.candidate_id, fit_b.candidate_id)
                        self.assertEqual(fit_a.status, fit_b.status)
                        self.assertEqual(fit_a.cuboid is None, fit_b.cuboid is None)
                        if fit_a.cuboid is not None:
                            for name in (
                                "base_center_mm",
                                "length_axis",
                                "length_mm",
                                "width_mm",
                                "height_mm",
                            ):
                                self.assertEqual(
                                    getattr(fit_a.cuboid, name),
                                    getattr(fit_b.cuboid, name),
                                )
                    self.assertEqual(len(control.items), len(parallel.items))
                    for a, b in zip(control.items, parallel.items):
                        self.assertEqual(a.candidate_id, b.candidate_id)
                        np.testing.assert_array_equal(a.xyz_mm, b.xyz_mm)
        print(
            "STREAMING_EXACT_PARITY",
            algorithm.ALGORITHM_ID,
            len(inputs),
            "source frames",
            flush=True,
        )

    def test_reversed_worker_completions_publish_in_order_with_full_queues(self):
        with patch.object(
            runtime, "Supervisor", partial(Supervisor, entrypoint=controlled_worker)
        ):
            with dai.Pipeline(False) as p:
                source = p.create(Source)
                detector = p.create(MeasureAnythingDetector).build(
                    *source.outputs, PLANE, numWorkers=2
                )
                dimensioner = p.create(MeasureAnythingDimensioner).build(detector.out)
                dq = detector.out.createOutputQueue(maxSize=1, blocking=True)
                mq = dimensioner.out.createOutputQueue(maxSize=1, blocking=True)
                p.start()
                for sequence in (1, 9, 17, 28):
                    for port, message in zip(source.outputs, messages(sequence)):
                        port.send(message)
                time.sleep(1.2)  # Deliberately saturate both return paths.
                for sequence in (1, 9, 17, 28):
                    result = dq.get(timedelta(seconds=10))
                    fit = mq.get(timedelta(seconds=10))
                    self.assertEqual(result.getSequenceNum(), sequence)
                    self.assertEqual(fit.getSequenceNum(), sequence)
                p.stop()
            # Read the final counters after the detector thread stops. The
            # consumer can get the last result before send() returns.
            self.assertEqual(detector._runtimeCounters["admitted"], 4)
            self.assertEqual(detector._runtimeCounters["published"], 4)
            self.assertEqual(detector._runtimeCounters["cancelled"], 0)

    def test_fast_worker_slot_releases_before_slow_head_while_preserving_fifo(self):
        timings = {}

        class TrackingSupervisor(Supervisor):
            def release(self, job):
                timings[job.ticket] = dict(job.timing)
                return super().release(job)

        with patch.object(
            runtime,
            "Supervisor",
            partial(TrackingSupervisor, entrypoint=slow_head_worker),
        ):
            with dai.Pipeline(False) as p:
                source = p.create(Source)
                detector = p.create(MeasureAnythingDetector).build(
                    *source.outputs, PLANE, numWorkers=2
                )
                dq = detector.out.createOutputQueue(maxSize=4, blocking=True)
                p.start()
                for sequence in (10, 20, 30):
                    for port, message in zip(source.outputs, messages(sequence)):
                        port.send(message)
                received = [dq.get(timedelta(seconds=10)) for _ in range(3)]
                p.stop()
        self.assertEqual([r.getSequenceNum() for r in received], [10, 20, 30])
        self.assertEqual(set(timings), {1, 2, 3})
        # Ticket 2 finished on worker B, released its slot immediately, and
        # ticket 3 started on that same worker BEFORE slow ticket 1 finished.
        self.assertEqual(timings[2]["pid"], timings[3]["pid"])
        self.assertNotEqual(timings[1]["pid"], timings[2]["pid"])
        self.assertLess(timings[3]["started_ns"], timings[1]["ended_ns"])
        self.assertEqual(detector._runtimeCounters["admitted"], 3)
        self.assertEqual(detector._runtimeCounters["published"], 3)
        self.assertEqual(detector._runtimeCounters["cancelled"], 0)
        self.assertFalse(multiprocessing.active_children())

    def test_stop_with_unconsumed_outputs(self):
        for _ in range(2):
            with dai.Pipeline(False) as p:
                source = p.create(Source)
                detector = p.create(MeasureAnythingDetector).build(
                    *source.outputs, PLANE, numWorkers=2
                )
                output = detector.out.createOutputQueue(maxSize=1, blocking=True)
                p.start()
                for sequence in range(1, 5):
                    for port, message in zip(source.outputs, messages(sequence)):
                        port.send(message)
                time.sleep(2)
                started = time.monotonic()
                p.stop()
                self.assertLess(time.monotonic() - started, 4)
                del output
            self.assertFalse(multiprocessing.active_children())


if __name__ == "__main__":
    unittest.main(verbosity=2)
