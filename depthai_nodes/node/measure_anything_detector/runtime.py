"""Per-stream spawned detector supervisor, with bounded ownership and recovery."""

import ctypes
import hashlib
import logging
import multiprocessing
import os
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

from depthai_nodes.algorithms import measure_anything as algorithm

from . import transport

logger = logging.getLogger(__name__)


def settings_digest():
    return hashlib.sha256(
        Path(algorithm.__file__)
        .with_name("implementation")
        .joinpath("scoped-settings.json")
        .read_bytes()
    ).hexdigest()


def manifest_digest():
    algorithm.validate_manifest()
    return hashlib.sha256(
        Path(algorithm.__file__).with_name("manifest.json").read_bytes()
    ).hexdigest()


def verified_limits(limits):
    """Require a measured limit for each numerical backend before accepting READY."""
    return (
        isinstance(limits, dict)
        and limits.get("opencv") == 1
        and all(type(value) in (int,) and value == 1 for value in limits.values())
        and all(
            any(
                f"{module}:{backend}" in limits
                for backend in ("openblas", "accelerate")
            )
            for module in ("numpy", "scipy")
        )
    )


def isolate_threads():
    """Limit the pinned wheels on the spawned thread that runs detection."""
    import cv2
    import numpy
    import scipy.linalg

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    cv2.setNumThreads(0 if sys.platform == "darwin" else 1)
    limits = {"opencv": cv2.getNumThreads()}
    libraries = {}
    for module in (numpy, scipy, cv2):
        if not module.__file__:
            raise RuntimeError("Cannot locate worker numerical libraries")
        root = Path(module.__file__).parent
        if module is not cv2:
            config = getattr(module.__config__, "CONFIG", {})
            backend = (
                config.get("Build Dependencies", {})
                .get("blas", {})
                .get("name", "")
                .lower()
            )
            if backend == "accelerate":
                blas = ctypes.CDLL(
                    "/System/Library/Frameworks/Accelerate.framework/Accelerate"
                )
                if not hasattr(blas, "BLASSetThreading") or not hasattr(
                    blas, "BLASGetThreading"
                ):
                    raise RuntimeError(
                        "Verifying Accelerate threads requires macOS 15 or newer"
                    )
                # BLAS_THREADING_SINGLE_THREADED is 1 in vecLib/thread_api.h.
                if blas.BLASSetThreading(1) != 0:
                    raise RuntimeError("Cannot set Accelerate to single-threaded mode")
                limits[f"{root.name}:accelerate"] = blas.BLASGetThreading()
            elif "openblas" not in backend:
                raise RuntimeError(
                    f"Cannot verify {root.name} BLAS backend: {backend!r}"
                )
        for directory in (
            root / ".dylibs",
            root / ".libs",
            root.parent / (root.name + ".libs"),
        ):
            if directory.is_dir():
                for path in directory.iterdir():
                    if "openblas" in path.name or "gomp" in path.name:
                        libraries[path] = root.name
    for path, module_name in sorted(libraries.items()):
        library = ctypes.CDLL(str(path))
        found = False
        for prefix, suffix in (
            ("scipy_", ""),
            ("", ""),
            ("", "64_"),
            ("scipy_", "64_"),
        ):
            setter = getattr(
                library, prefix + "openblas_set_num_threads" + suffix, None
            )
            getter = getattr(
                library, prefix + "openblas_get_num_threads" + suffix, None
            )
            if setter is not None and getter is not None:
                setter.argtypes = [ctypes.c_int]
                setter(1)
                getter.restype = ctypes.c_int
                limits[path.name] = getter()
                limits[f"{module_name}:openblas"] = limits[path.name]
                found = True
                break
        if not found and "gomp" in path.name:
            library.omp_set_num_threads(1)
            limits[path.name] = library.omp_get_max_threads()
            found = True
        if not found:
            raise RuntimeError(f"Cannot verify thread isolation for {path.name}")
    if not verified_limits(limits):
        raise RuntimeError(f"Worker thread limits not applied: {limits}")
    return limits


def serve(connection, name, identity):
    """Importable spawn entry point; only numerical detection runs here."""
    memory = None
    try:
        manifest = manifest_digest()
        limits = isolate_threads()
        components = algorithm.create_components()
        memory = SharedMemory(name=name)
        transport.send(
            connection,
            dict(
                kind="ready",
                identity=identity,
                candidate=algorithm.ALGORITHM_ID,
                settings=settings_digest(),
                manifest=manifest,
                limits=limits,
                pid=os.getpid(),
            ),
        )
        while True:
            request = transport.receive(connection)
            if request is None:
                return
            if (
                not isinstance(request, dict)
                or set(request) != {"identity", "scene"}
                or request["identity"][:3] != identity
            ):
                raise ValueError("Invalid worker request identity")
            job_identity = request["identity"]
            started = time.monotonic_ns()
            scene = candidates = None
            response: dict
            try:
                scene, image_start = transport.unpack_scene(
                    memory.buf, request["scene"]
                )
                candidates = components.find_candidates(scene)
                rows = transport.pack_results(
                    memory.buf, candidates, scene.cloud.xyz_mm, image_start
                )
                response = dict(
                    kind="result", identity=job_identity, rows=rows, error=None
                )
            except Exception as exc:
                response = dict(
                    kind="result",
                    identity=job_identity,
                    rows=[],
                    error=f"{type(exc).__name__}: {exc}"[:512],
                )
            finally:
                scene = candidates = None
            response.update(
                started_ns=started, ended_ns=time.monotonic_ns(), pid=os.getpid()
            )
            transport.send(connection, response)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        logger.exception("Measure Anything worker stopped")
    finally:
        if memory is not None:
            memory.close()
        connection.close()


@dataclass
class Job:
    ticket: int
    revision: int
    worker: int
    identity: list
    scene: object
    image_start: int
    deadline: float
    done: bool = False
    candidates: object = None
    error: str | None = None
    timing: dict | None = None


@dataclass
class Slot:
    memory: SharedMemory
    incarnation: int = 0
    process: object = None
    connection: object = None
    receiver: object = None
    ready: bool = False
    deadline: float = 0
    job: Job | None = None
    recoveries: int = 0


class Supervisor:
    """One fixed slot per worker; a completed job holds its slot until publication."""

    def __init__(
        self,
        count,
        *,
        running=lambda: True,
        startup_timeout=10.0,
        job_timeout=12.0,
        recovery_limit=2,
        entrypoint=serve,
    ):
        self.count, self.running = count, running
        self.startup_timeout, self.job_timeout = startup_timeout, job_timeout
        self.recovery_limit, self.entrypoint = recovery_limit, entrypoint
        self.context = multiprocessing.get_context("spawn")
        self.instance = uuid.uuid4().hex
        self.settings = settings_digest()
        self.manifest = manifest_digest()
        self.slots = []
        self.counters = Counter()
        self.fatal = None
        self.closed = False

    def start(self):
        reserve = 4 * 1024**2
        if sys.platform == "linux":
            stat = os.statvfs("/dev/shm")
            if (
                stat.f_bavail * stat.f_frsize
                < self.count * transport.CAPACITY + reserve
            ):
                raise RuntimeError("Insufficient shared memory including 4 MiB reserve")
        try:
            for _ in range(self.count):
                slot = Slot(SharedMemory(create=True, size=transport.CAPACITY))
                self.slots.append(slot)
                if sys.platform == "linux":
                    # ftruncate leaves sparse tmpfs pages. A concurrent allocation
                    # after statvfs could otherwise cause SIGBUS on first write.
                    fd = getattr(slot.memory, "_fd", -1)
                    allocate = getattr(os, "posix_fallocate", None)
                    if fd < 0 or allocate is None:
                        raise RuntimeError("Cannot reserve Linux shared memory")
                    allocate(fd, 0, transport.CAPACITY)
            for index in range(self.count):
                self._spawn(index)
            while not all(slot.ready for slot in self.slots):
                if not self.running():
                    # The pipeline may stop while spawned interpreters import.
                    # Release their slots without reporting a node failure.
                    self.close()
                    return self
                self.poll(starting=True)
                if self.fatal:
                    raise RuntimeError(self.fatal)
                time.sleep(0.005)
        except BaseException:
            self.close()
            raise
        return self

    def _identity(self, index):
        return [self.instance, index, self.slots[index].incarnation]

    def _spawn(self, index):
        slot = self.slots[index]
        slot.ready = False
        slot.connection, child = self.context.Pipe()
        slot.receiver = transport.Receiver(slot.connection)
        slot.process = self.context.Process(
            target=self.entrypoint,
            args=(child, slot.memory.name, self._identity(index)),
            name=f"measure-anything-{index}-{slot.incarnation}",
        )
        slot.deadline = time.monotonic() + self.startup_timeout
        try:
            slot.process.start()
        finally:
            child.close()

    @property
    def idle(self):
        return next(
            (i for i, s in enumerate(self.slots) if s.ready and s.job is None), None
        )

    def submit(self, ticket, revision, scene):
        index = self.idle
        if index is None or self.fatal:
            raise RuntimeError("No healthy free worker")
        slot = self.slots[index]
        wire, retained, image_start = transport.pack_scene(slot.memory.buf, scene)
        identity = self._identity(index) + [ticket, revision]
        job = Job(
            ticket,
            revision,
            index,
            identity,
            retained,
            image_start,
            time.monotonic() + self.job_timeout,
        )
        slot.job = job
        self.counters["admitted"] += 1
        try:
            transport.send(slot.connection, dict(identity=identity, scene=wire))
        except Exception as exc:
            self._fault(index, f"dispatch: {exc}")
        return job

    def _stop(self, slot):
        if slot.process is not None:
            if slot.process.pid is not None:
                if slot.process.is_alive():
                    slot.process.terminate()
                slot.process.join(0.5)
                if slot.process.is_alive():
                    slot.process.kill()
                    slot.process.join(0.5)
                if slot.process.is_alive():
                    raise RuntimeError("Worker writer could not be stopped")
            slot.process.close()
            slot.process = None
        if slot.connection is not None:
            slot.connection.close()
            slot.connection = None
        slot.ready = False

    def _terminal(self, slot, error):
        if slot.job is not None and not slot.job.done:
            slot.job.done, slot.job.error = True, error
            self.counters["failed"] += 1

    def _fault(self, index, error, *, starting=False):
        slot = self.slots[index]
        logger.warning("Detector worker %d/%d: %s", index, slot.incarnation, error)
        self.counters[error.split(":")[0]] += 1
        # No reader may access a failed writer's memory until the writer is dead.
        self._stop(slot)
        self._terminal(slot, error)
        if starting or slot.recoveries >= self.recovery_limit:
            self.fatal = f"Detector worker {index} recovery exhausted: {error}"
            for other in self.slots:
                self._stop(other)
                self._terminal(other, self.fatal)
            return
        slot.recoveries += 1
        slot.incarnation += 1
        self.counters["restarts"] += 1
        try:
            self._spawn(index)
        except Exception as exc:
            self.fatal = f"Worker replacement failed: {exc}"
            for other in self.slots:
                self._stop(other)
                self._terminal(other, self.fatal)

    def poll(self, *, starting=False):
        if self.fatal:
            return
        now = time.monotonic()
        for index, slot in enumerate(self.slots):
            try:
                available, response = slot.receiver.try_receive()
                if available:
                    if not slot.ready:
                        if (
                            not isinstance(response, dict)
                            or response.get("kind") != "ready"
                            or response.get("identity") != self._identity(index)
                            or response.get("candidate") != algorithm.ALGORITHM_ID
                            or response.get("settings") != self.settings
                            or response.get("manifest") != self.manifest
                            or response.get("pid") != slot.process.pid
                            or not verified_limits(response.get("limits"))
                        ):
                            raise ValueError("READY mismatch")
                        slot.ready = True
                        logger.debug("Measure Anything READY %s", response)
                    else:
                        job = slot.job
                        if (
                            job is None
                            or job.done
                            or not isinstance(response, dict)
                            or set(response)
                            != {
                                "kind",
                                "identity",
                                "rows",
                                "error",
                                "started_ns",
                                "ended_ns",
                                "pid",
                            }
                            or response["kind"] != "result"
                            or response["identity"] != job.identity
                            or response["pid"] != slot.process.pid
                            or type(response["started_ns"]) not in (int,)
                            or type(response["ended_ns"]) not in (int,)
                            or response["ended_ns"] < response["started_ns"]
                        ):
                            raise ValueError("stale or malformed result")
                        if response["error"] is not None:
                            if (
                                not isinstance(response["error"], str)
                                or len(response["error"]) > 512
                            ):
                                raise ValueError("malformed failure")
                            self._terminal(slot, response["error"])
                        else:
                            job.candidates = transport.unpack_results(
                                slot.memory.buf,
                                response["rows"],
                                job.scene.cloud.xyz_mm,
                                job.image_start,
                            )
                            job.done = True
                            self.counters["completed"] += 1
                        job.timing = {
                            k: response[k] for k in ("started_ns", "ended_ns", "pid")
                        }
                        logger.debug(
                            "Measure Anything completed ticket=%d worker=%d incarnation=%d %s",
                            job.ticket,
                            index,
                            slot.incarnation,
                            job.timing,
                        )
                if not slot.process.is_alive():
                    raise RuntimeError("worker exited")
                if not slot.ready and now >= slot.deadline:
                    raise TimeoutError("startup timeout")
                if slot.job and not slot.job.done and now >= slot.job.deadline:
                    raise TimeoutError("job timeout")
            except Exception as exc:
                self._fault(index, f"{type(exc).__name__}: {exc}", starting=starting)
                if self.fatal:
                    return

    def release(self, job):
        slot = self.slots[job.worker]
        if slot.job is not job or not job.done:
            raise RuntimeError("Invalid slot release")
        job.candidates = job.scene = None
        slot.job = None
        self.counters["published"] += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        for slot in self.slots:
            self._stop(slot)
            if slot.job is not None:
                if not slot.job.done:
                    self.counters["cancelled"] += 1
                slot.job.candidates = slot.job.scene = None
                slot.job = None
            slot.memory.close()
            slot.memory.unlink()
        logger.info("Measure Anything supervisor stopped: %s", dict(self.counters))
