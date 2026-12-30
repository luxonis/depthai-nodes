# MeasureAnything implementation and evidence

`MeasureAnythingDetector` and `MeasureAnythingDimensioner` share the frozen
Luxonis measurement algorithm in
[`implementation/`](../../depthai_nodes/algorithms/measure_anything/implementation).
Node class docstrings describe wiring, calibration, configuration and outputs:
[detector](../../depthai_nodes/node/measure_anything_detector/measure_anything_detector.py)
and [dimensioner](../../depthai_nodes/node/measure_anything_dimensioner/measure_anything_dimensioner.py).
Integration requirements are in [CONTRIBUTING.md](../../CONTRIBUTING.md#measureanything-integration).

## Ordered streaming

`MeasureAnythingDetector.build(..., numWorkers=1)` runs detection inline by default.
Set `numWorkers` to 2, 3 or 4 for persistent spawned processes. Start the pipeline
under `if __name__ == "__main__":` so spawned workers can import the main module.
Direct `process()` calls remain synchronous. Use them only when streaming is stopped.

Each worker owns one 15 MiB shared memory slot. Linux needs at least 4 MiB free
in `/dev/shm` beyond these slots. The parent reserves all Linux slots with
`posix_fallocate` before starting workers. Unsupported allocation or insufficient
space fails startup. Spawned workers verify the OpenCV and NumPy/SciPy BLAS
thread limits. Accelerate requires macOS 15 or later for this check.
Use the inline default where the installed backend cannot be verified. The parent keeps the SDK messages, the selected
plane and source timestamps. Workers receive numerical data and calibration.
The detector publishes each result in input order and copies selected points before
reusing that slot. A slow earlier frame can delay later results. The dimensioner
fits objects in the parent. Failed frames remain distinct from empty results.

## Frozen identity

Both nodes use pure-Python `hybrid_py_02/v005`, candidate
`algorithm-5092a770ba604244badf766de352e4b3`. The evaluated source is
`0fe1bb41c2fc49bfeb1829feea4653b53f28eda6`. The
[manifest](../../depthai_nodes/algorithms/measure_anything/manifest.json)
maps all 9 pure-Python algorithm modules from `algorithms/hybrid_py_02/` into
`depthai_nodes/algorithms/measure_anything/implementation/hybrid/`, records the
runtime adapters, and pins the settings (`scoped-settings.json`, including
embedded compact measurement calibration of 137,890 bytes), Python source
archive, dependencies, and installed files.

The reviewed computation requires only Python stdlib, NumPy 2.2.6, and headless
OpenCV 4.12.0.88 (no custom C/C++ kernels, no SciPy calls at inference, and no
external weight files). The `measure-anything` extra retains the repository
numerical pins (`numpy==2.2.6`, `opencv-python-headless==4.12.0.88`,
`scipy==1.15.3`) for worker thread-isolation compatibility. No custom compiler
or native build is required. The optional `box-measurement` extra provides
Open3D for support-plane calibration in applications that need it.

The standalone
[interactive guide](../../depthai_nodes/algorithms/measure_anything/implementation/visualization.html)
(SHA-256 `14694f59d233d1da743f7347a070eb51bf1ed9ba2bd30c4b5ecae63c68a6c401`, copied
byte-for-byte from `BoxLabRunners` after passing independent selection review)
documents all 882 validation outcomes, four full-resolution unblurred validation
replays (`V870`, `V861`, `V158`, `V762`), and the combined validation and
held-out test receipts.

## Evaluation and integration coverage

The [aggregate evidence](../../depthai_nodes/algorithms/measure_anything/implementation/evaluation-evidence.json)
describes the frozen source on release `release-94ace9eefc1e44a7b9b43b47c71794b4`.
Both splits use a supplied plane, the same execution declaration, and
`boxlab-run-metrics/3`. Both completed 882/882 snapshots without a processing failure.

| Split      | Hits / FP / misses (Recall) | Precision | Complete / refs | All ≤ 5 mm / refs | L/W/H MAE (mm)       | L/W/H MRAE (%)      | L/W/H contributors |
| ---------- | --------------------------- | --------- | --------------- | ----------------- | -------------------- | ------------------- | ------------------ |
| Validation | 925 / 26 / 25 (97.37%)      | 97.27%    | 925/950         | 324/950 (34.11%)  | 12.72 / 11.55 / 4.48 | 3.03 / 3.72 / 2.41  | 925 / 925 / 925    |
| Test       | 928 / 18 / 25 (97.38%)      | 98.10%    | 928/953         | 331/953 (34.73%)  | 11.77 / 10.65 / 4.14 | 2.95 / 3.60 / 2.05  | 928 / 928 / 928    |

Errors use complete matches. Each relative error uses its assigned reference
dimension before averaging. Median and 95th-percentile held-out test errors
remain suppressed per Workbench privacy policy. Individual matches, ranked
examples, and raw receipts are unavailable here.

The [synthetic comparison](comparison.json) verifies exact parity against the
frozen source archive (`4c6da7bb3a8463c3b52d8bb25646f740602b1470c0c70cfda44e3fc8ace83ddf`)
across all nine synthetic scenes (`atol=1e-8, rtol=0`) plus 50 real decoded
TRAIN scenes (82 candidates, 54 eligible — 100% bit-exact decisions, ordered
index hashes, and fitted cuboids). Run
`python -m pytest tests/measure_anything_reference` with the extra installed.

## Limits

Preserve the scene's plane, unrectified camera grids, calibration, and point order
(continuity features depend on detector-emitted segment order).
A failed frame, an empty result, and an incomplete fit have different meanings.
The source scores do not establish device throughput or downstream accuracy.
Roll back by restoring the entire previously verified package and dependencies.
