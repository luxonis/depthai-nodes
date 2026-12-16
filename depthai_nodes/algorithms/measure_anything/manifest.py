"""Integrity checks for the installed MeasureAnything implementation.

File keys are repository-relative paths beginning with ``depthai_nodes/``. Hashes
cover raw installed bytes and exclude this self-describing manifest. The selected implementation uses no custom native kernels or binaries.
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_SOURCE_COMMIT = "1fc378ca9102dff95b077005e1c59d242b54795d"
_EVIDENCE_COMMIT = "a0b8e8d61179a139da1ce7ec0040e8d43421cdcf"
_REFERENCE_VISUALIZATION_SHA256 = (
    "1acb0deb17fe39015e014906709769033e7306cc923fb362807223dddddf8166"
)
_REFERENCE_EVIDENCE_SHA256 = (
    "d9f766ee08f56261079db10df0e1936d25e9d56dc6f870d0ea4cc9023baf058b"
)
_EVIDENCE_SHA256 = "f6e80a9aeec2752f7a8749cbb9949c676779dc22e158edc7666faa6fdd6a6c3e"
_BINARY_DISTRIBUTION = (
    "No custom native kernels, sources, build flags, or binaries; "
    "computation uses NumPy, SciPy, and OpenCV."
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: str) -> str:
    _require(
        isinstance(value, str) and bool(_DIGEST.fullmatch(value)), "Invalid SHA-256"
    )
    return value


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _covered_files(root: Path) -> set[str]:
    package = root / "depthai_nodes"
    paths = set()
    directories = [
        package / "algorithms" / "measure_anything",
        package / "node" / "measure_anything_detector",
        package / "node" / "measure_anything_dimensioner",
    ]
    for directory in directories:
        for path in directory.rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix != ".pyc"
                and path != directories[0] / "manifest.json"
            ):
                paths.add(path.relative_to(root).as_posix())
    paths.add("depthai_nodes/algorithms/__init__.py")
    paths.add("depthai_nodes/message/support_plane.py")
    for path in (package / "message").glob("measure_anything*.py"):
        paths.add(path.relative_to(root).as_posix())
    return paths


def _validate(root: Path, manifest: dict, *, check_bindings: bool = True) -> dict:
    from . import (
        _ALGORITHM_NAME,
        _CONFIGURATION_VERSION,
        ALGORITHM_ID,
        IMPLEMENTATION_NAME,
    )

    _require(
        manifest["schema_version"] == "measure-anything-algorithm-manifest/4",
        "Unknown manifest schema",
    )
    implementation = manifest["implementation"]
    package_path = f"depthai_nodes/algorithms/measure_anything/{IMPLEMENTATION_NAME}"
    _require(
        implementation["name"] == _ALGORITHM_NAME, "Implementation binding mismatch"
    )
    _require(
        implementation["package_path"] == package_path, "Implementation path mismatch"
    )
    _require(
        implementation["configuration_path"] == package_path + "/scoped-settings.json",
        "Configuration path mismatch",
    )
    _require(
        implementation["configuration_pointer"] == "/configuration",
        "Configuration pointer mismatch",
    )
    _require(
        implementation["binary_distribution"] == _BINARY_DISTRIBUTION
        and implementation["native_build_flags"] == []
        and implementation["tested_native_binaries"] == [],
        "Native build metadata does not describe the selected NumPy implementation",
    )
    files = implementation["files_sha256"]
    _require(
        set(files) == _covered_files(root),
        "Incomplete port file coverage",
    )
    for name, expected in files.items():
        path = PurePosixPath(name)
        _require(
            path.parts[0] == "depthai_nodes"
            and not path.is_absolute()
            and ".." not in path.parts,
            "Unsafe manifest file path",
        )
        actual_path = root.joinpath(*path.parts)
        _require(
            actual_path.resolve().is_relative_to((root / "depthai_nodes").resolve()),
            "Manifest path escapes package",
        )
        _require(
            hashlib.sha256(actual_path.read_bytes()).hexdigest() == _digest(expected),
            f"File hash mismatch: {name}",
        )
    settings_bytes = (root / implementation["configuration_path"]).read_bytes()
    _require(
        hashlib.sha256(settings_bytes).hexdigest()
        == _digest(implementation["configuration_sha256"]),
        "Configuration byte hash mismatch",
    )
    settings = json.loads(settings_bytes)
    configuration = settings["configuration"]
    source = manifest["source"]
    _require(
        source["evidence_path"] == package_path + "/evaluation-evidence.json",
        "Evidence path mismatch",
    )
    evidence_bytes = (root / source["evidence_path"]).read_bytes()
    evidence = json.loads(evidence_bytes)
    _require(
        hashlib.sha256(settings_bytes).hexdigest() == evidence["settings_sha256"],
        "Frozen settings byte hash mismatch",
    )
    candidate = manifest["candidate"]
    original = evidence["validation"]["run"]["candidate"]
    _require(
        candidate["id"] == original["candidate_id"] == ALGORITHM_ID,
        "Candidate binding mismatch",
    )
    for field in ("code_sha256", "configuration_sha256", "dependencies_sha256"):
        _require(
            _digest(candidate[field]) == original[field],
            f"Original candidate {field} mismatch",
        )
    _require(
        hashlib.sha256(
            _canonical(
                {"algorithm": settings["algorithm"], "parameters": configuration}
            )
        ).hexdigest()
        == candidate["configuration_sha256"],
        "Canonical configuration hash mismatch",
    )
    _require(
        candidate["weight_sha256s"] == original["weight_sha256s"] == [],
        "Unexpected weights",
    )
    _require(
        candidate["image_digest"] is None
        and evidence["image"] is None
        and candidate["build_kind"]
        == evidence["build"]["kind"]
        == "native-source-archive"
        and candidate["build_sha256"]
        == original["build_sha256"]
        == evidence["build"]["artifact"]["sha256"],
        "Executed native build mismatch",
    )
    _require(source["algorithm"] == _ALGORITHM_NAME, "Algorithm name mismatch")
    _require(
        source["configuration_version"] == _CONFIGURATION_VERSION,
        "Configuration version mismatch",
    )
    _require(
        settings["algorithm"] == f"algorithms.{_ALGORITHM_NAME}",
        "Settings algorithm mismatch",
    )
    _require(
        source["settings_path"]
        == f"algorithms/{_ALGORITHM_NAME}/configurations/{_CONFIGURATION_VERSION}.json",
        "Canonical settings path mismatch",
    )
    _require(
        source["settings_file_sha256"] == evidence["settings_sha256"],
        "Canonical settings byte hash mismatch",
    )
    _require(
        source["commit"] == evidence["source_commit"] == _SOURCE_COMMIT,
        "Frozen source revision mismatch",
    )
    _require(
        source["evidence_commit"] == _EVIDENCE_COMMIT, "Evidence revision mismatch"
    )
    _require(source["publisher"] == "Luxonis", "Reference publisher mismatch")
    _require(
        evidence["public_export"]["schema_version"] == "public-evidence-export/1"
        and evidence["public_export"]["reference_evidence_sha256"]
        == _REFERENCE_EVIDENCE_SHA256,
        "Public evidence export provenance mismatch",
    )
    original_files = evidence["provenance"]["source_files_sha256"]
    for digest in original_files.values():
        _digest(digest)
    modules = {
        _ALGORITHM_NAME: "hybrid",
        "diverse_ad_hybrid_03": "shape",
        "diverse_baseline_refinement_02": "refinement",
        "diverse_open_02": "segmentation",
    }
    expected_ports = {}
    for name in original_files:
        if name.startswith("algorithms/") and name.endswith(".py"):
            _, module, filename = name.split("/")
            expected_ports[name] = f"{modules[module]}/{filename}"
    _require(
        source["source_to_port"] == expected_ports
        and all(
            package_path + "/" + target in files for target in expected_ports.values()
        ),
        "Source-to-port mapping mismatch",
    )
    review = evidence["review"]
    _require(
        review["source_commit"] == source["commit"]
        and bool(review["provider"].strip())
        and review["status"] == "completed"
        and all(finding.get("resolution") for finding in review["findings"]),
        "Frozen source review mismatch",
    )
    visualization = manifest["visualization"]
    _require(
        visualization["path"] == package_path + "/visualization.html",
        "Visualization path mismatch",
    )
    _require(
        visualization["sha256"] == files[visualization["path"]],
        "Visualization file hash mismatch",
    )
    _require(
        visualization["source_publisher"] == source["publisher"]
        and visualization["source_commit"] == _EVIDENCE_COMMIT
        and visualization["source_path"]
        == f"algorithms/{_ALGORITHM_NAME}/visualization.html",
        "Visualization source mismatch",
    )
    _digest(visualization["source_sha256"])
    html = (root / visualization["path"]).read_text(encoding="utf-8")
    match = re.search(
        r'<script id="evidence" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if match is None:
        raise ValueError("Missing visualization evidence")
    displayed = json.loads(match[1])
    _require(
        displayed["record_sha256"] == _REFERENCE_EVIDENCE_SHA256
        and displayed["review_sha256"] == review["sha256"]
        and visualization["reference_sha256"]
        == visualization["source_sha256"]
        == _REFERENCE_VISUALIZATION_SHA256,
        "Public visualization export provenance mismatch",
    )
    _require(
        displayed["candidate"] == original
        and displayed["parameters"] == configuration
        and displayed["source_commit"] == source["commit"]
        and displayed["settings_sha256"] == evidence["settings_sha256"]
        and displayed["release_id"] == evidence["validation"]["run"]["release_id"],
        "Visualization candidate or configuration mismatch",
    )
    for key, target in (("validation", "validation"), ("test", "held_out_result")):
        split = displayed["splits"][key]
        evaluation = evidence[target]["evaluation"]
        _require(
            split.get("metrics") == evaluation["metrics"]
            and split["suppressed_metrics"] == evaluation["suppressed_metrics"]
            and split["feedback"] == evaluation["feedback"]
            and split["receipt_sha256"] == evidence[target]["receipt_sha256"],
            "Visualization metrics mismatch",
        )
    _require(
        visualization["sha256"] == _REFERENCE_VISUALIZATION_SHA256,
        "Visualization bytes differ from the frozen source",
    )
    inputs = manifest["inputs"]
    _require(
        set(inputs["modalities"]) == set(settings["execution"]["modalities"]),
        "Input modalities mismatch",
    )
    _require(
        inputs["input_mode"] == settings["input_mode"] == "supplied_plane",
        "Plane mode mismatch",
    )
    _require(
        inputs["length_unit"] == "mm" and inputs["plane_orientation"] == "upward",
        "Scene conventions mismatch",
    )
    _require(
        inputs.get("validation_grids")
        == {
            "color": "2000x1500 NV12 decoded to RGB",
            "left_right": "1280x800 GRAY8 unrectified",
            "depth": "768x480 rectified when present (70 of 88), absent otherwise",
        },
        "Validation grids mismatch",
    )
    _require(
        manifest["port_verification"].get("numerical_dependencies")
        == {"numpy": "2.2.6", "scipy": "1.15.3", "opencv-python-headless": "4.12.0.88"},
        "Numerical dependency pins mismatch",
    )
    held_out = evidence["held_out_result"]
    request = held_out["test_request"]
    test_run = held_out["run"]
    _require(
        request["schema_version"] == "boxlab-test-request/1"
        and request["status"] == "approved"
        and displayed["test_request"]
        == {"id": request["id"], "status": request["status"]}
        and bool(request["id"])
        and request["id"] == test_run["test_request_id"]
        and isinstance(request["run_ids"], list)
        and test_run["id"] in request["run_ids"]
        and bool(_DIGEST.fullmatch(request["authorization_sha256"]))
        and request["authorization_sha256"] == test_run["authorization_sha256"]
        and request["release_id"]
        == test_run["release_id"]
        == evidence["validation"]["run"]["release_id"]
        and request["input_mode"] == test_run["input_mode"] == settings["input_mode"]
        and request["feedback_timing"] == settings["feedback_timing"]
        and test_run["candidate"] == original,
        "Held-out approval is not linked to the selected candidate and run",
    )
    for key in ("validation", "held_out_result"):
        run, evaluation = evidence[key]["run"], evidence[key]["evaluation"]
        _require(
            run["candidate"] == original
            and run["id"] == displayed["splits"][run["split"]]["run_id"]
            and evaluation["id"] == displayed["splits"][run["split"]]["evaluation_id"]
            and run["split"] == ("validation" if key == "validation" else "test")
            and evaluation["id"] == run["evaluation_id"]
            and evaluation["run_id"] == run["id"]
            and run["input_mode"] == settings["input_mode"]
            and run["execution"] == evidence["validation"]["run"]["execution"]
            and run["policy"] == evidence["validation"]["run"]["policy"]
            and evaluation["policy"] == run["policy"],
            "Evaluation candidate or settings mismatch",
        )
        _require(
            hashlib.sha256(_canonical(run["policy"])).hexdigest()
            == run["policy_sha256"],
            "Public scoring policy digest mismatch",
        )
        _require(
            run["status"] == "sealed"
            and evaluation["status"] == "completed"
            and run["accepted_count"] == run["expected_count"],
            "Incomplete frozen evaluation",
        )
    _require(
        hashlib.sha256(evidence_bytes).hexdigest() == _EVIDENCE_SHA256,
        "Frozen evaluation evidence byte hash mismatch",
    )
    verification = manifest["port_verification"]
    _require(
        verification["record_path"].startswith("docs/measure-anything/"),
        "Missing promotion record",
    )
    _require(
        verification["reference_artifact"] == original["build_sha256"],
        "Port reference mismatch",
    )
    comparison = verification["comparison"]
    _require(
        comparison["path"] == "docs/measure-anything/comparison.json"
        and bool(
            re.fullmatch(
                r"https://github\.com/luxonis/depthai-nodes/blob/[0-9a-f]{40}/"
                + re.escape(comparison["path"]),
                comparison["url"],
            )
        ),
        "Comparison reference mismatch",
    )
    _digest(comparison["sha256"])
    _require(
        bool(verification["adaptations"])
        and all(
            isinstance(value, str) and value.strip()
            for value in verification["adaptations"]
        ),
        "Missing port adaptations",
    )
    if check_bindings:
        from depthai_nodes.node import MeasureAnythingDetector as PublicDetector
        from depthai_nodes.node import MeasureAnythingDimensioner as PublicDimensioner
        from depthai_nodes.node.measure_anything_detector import MeasureAnythingDetector
        from depthai_nodes.node.measure_anything_dimensioner import (
            MeasureAnythingDimensioner,
        )

        _require(
            MeasureAnythingDetector.algorithm_id
            == MeasureAnythingDimensioner.algorithm_id
            == ALGORITHM_ID,
            "Node algorithm binding mismatch",
        )
        _require(
            PublicDetector is MeasureAnythingDetector
            and PublicDimensioner is MeasureAnythingDimensioner,
            "Public node export binding mismatch",
        )
    return manifest


def validate_manifest() -> dict:
    """Validate source identity, evaluation provenance, file hashes, and bindings.

    Returns:
        The manifest after successful validation.

    Raises:
        ValueError: If provenance, file coverage, or either node binding differs.
    """
    root = Path(__file__).resolve().parents[3]
    try:
        manifest = json.loads(
            Path(__file__).with_name("manifest.json").read_text(encoding="utf-8")
        )
        return _validate(root, manifest)
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid MeasureAnything manifest: {exc}") from exc
