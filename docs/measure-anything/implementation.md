# MeasureAnything implementation and evidence

`MeasureAnythingDetector` and `MeasureAnythingDimensioner` share the frozen
Luxonis measurement algorithm in
[`implementation/`](../../depthai_nodes/algorithms/measure_anything/implementation).
The [detector](../../depthai_nodes/node/measure_anything_detector/measure_anything_detector.py)
and [dimensioner](../../depthai_nodes/node/measure_anything_dimensioner/measure_anything_dimensioner.py)
class docstrings explain wiring, calibration, configuration and outputs.
The [interactive guide](../../depthai_nodes/algorithms/measure_anything/implementation/visualization.html)
explains the algorithm and the limits of the published aggregate results.
Integration requirements are in [CONTRIBUTING.md](../../CONTRIBUTING.md#measureanything-integration).

## Ordered streaming

`MeasureAnythingDetector.build()` defaults to `numWorkers=1`, which runs detection
inline. Set `numWorkers` to 2, 3 or 4 to use spawned processes that stay alive
for the stream. Start the pipeline under `if __name__ == "__main__":` so the
workers can import the main module. Direct `process()` calls are synchronous.
Use them before streaming starts or after it stops.

Each worker owns one 15 MiB shared memory slot. Linux needs at least 4 MiB free
in `/dev/shm` beyond these slots. On Linux, the parent reserves the slots with
`posix_fallocate` before starting workers. Startup fails if the filesystem cannot
reserve the space. Spawned workers verify the OpenCV and NumPy/SciPy BLAS thread
limits. Accelerate requires macOS 15 or later for this check.

Worker startup runs on the SDK thread and can finish after `pipeline.start()`
returns. If a startup or streaming error stops the detector, it releases the worker
resources, logs the error and sets `detector.streamingError`. Use a timed output
read and check `streamingError` while waiting for results. The pipeline stays open
so you can read any published batches before calling `pipeline.stop()`.

The parent keeps the SDK messages, the selected plane and source timestamps.
Workers receive numerical data and calibration. The detector copies selected
points before reusing a slot and publishes results in input order. A slow frame
can delay later results. The dimensioner fits objects in the parent process.

## Frozen identity

Both nodes use `diverse_ad_hybrid_oak4_python_01/v013`, candidate
`algorithm-7e41e5c2e92243cf89858a47fb37b056`. The evaluated source is
`1fc378ca9102dff95b077005e1c59d242b54795d`. Documentation revision
`a0b8e8d61179a139da1ce7ec0040e8d43421cdcf` supplies the unchanged walkthrough
and the approved test evidence. The [manifest](../../depthai_nodes/algorithms/measure_anything/manifest.json)
maps all 27 algorithm files to the four private Python modules. It lists the
runtime adapters and pins the settings, Python archive, dependencies and installed files.

The reviewed computation runs with NumPy 2.2.6, SciPy 1.15.3 and headless
OpenCV 4.12.0.88. Install the `measure-anything` extra in a clean environment
with a compatible binary wheel for each dependency. Those wheels are enough to
run the computation. The optional `box-measurement` extra provides Open3D
for support-plane calibration in applications that need it.

## Evaluation and integration coverage

The [aggregate evidence](../../depthai_nodes/algorithms/measure_anything/implementation/evaluation-evidence.json)
describes the frozen source on release `release-8cef034650a64712a319a7de6cc0d1d1`.
Both splits used a supplied plane, the same execution declaration and
`boxlab-run-metrics/3`. Each split completed all 88 snapshots without a
processing failure.

| Split      | Hits / false positives / misses | Complete / references | L/W/H MAE (mm)       | L/W/H mean relative absolute error (%) | L/W/H contributors |
| ---------- | ------------------------------- | --------------------- | -------------------- | -------------------------------------- | ------------------ |
| Validation | 106 / 1 / 8                     | 106/114               | 13.41 / 13.13 / 9.37 | 2.84 / 3.16 / 4.54                     | 106 / 106 / 106    |
| Test       | 100 / 1 / 7                     | 100/107               | 10.13 / 12.74 / 4.80 | 2.79 / 3.56 / 2.71                     | 100 / 100 / 100    |

The error metrics use complete matches. To compute mean relative absolute error,
divide each absolute error by its matched reference dimension before averaging.
Run approval preceded feedback disclosure. Median and 95th-percentile test
errors are suppressed.
Individual matches, ranked examples and raw receipts are unavailable here.

The [synthetic comparison](comparison.json) checks the port against the frozen
archive on Apple Silicon. It compares decisions and ordered row indices first,
then compares fitted dimensions and poses. It covers empty and repeated scenes,
separate objects, missing observations, weak evidence, a cropped view and
calibrated depth.
Run `python -m pytest tests/measure_anything_reference` with the extra installed.
Use `from depthai_nodes.algorithms.measure_anything import validate_manifest`
and call `validate_manifest()` to verify an installed package offline.

The archived computation and port also matched exactly on Linux AMD64 with
the same numerical dependencies. In the dropout and weak-contrast scenes,
NumPy can round the angle of a negative horizontal edge to float32 π or the
adjacent lower value. This changes which orientations reach the footprint fit.
The [regression test](../../tests/measure_anything_reference/test_hybrid.py)
uses the edge angle to select the corresponding archived geometry. For both
paths it requires exact decisions and ordered index hashes, with an absolute
tolerance of 1e-8 and zero relative tolerance for the geometry.

## Limits

Preserve the scene's plane, unrectified camera grids, calibration and point order.
Validation used NV12 decoded to 2000 × 1500 RGB and two unrectified GRAY8
views at 1280 × 800. Of 88 validation snapshots, 70 supplied a rectified
768 × 480 depth grid and 18 supplied none. Keep the actual calibrated grid
when available. With no depth grid, set only the extrinsics on a default
`dai.ImgTransformation()` and attach it to the point cloud. Specify the common
reference socket and device used by the image views. The adapter rejects frames
with partial grid metadata and leaves the grid unset for XYZ-only clouds.
A failed frame reports a processing error. An empty result reports zero eligible
objects, and an incomplete fit has missing measurements. The scores describe
accuracy on the frozen source evaluation. Device throughput and packaged node
accuracy require separate measurements.
Roll back by restoring the entire previously verified package and dependencies.
