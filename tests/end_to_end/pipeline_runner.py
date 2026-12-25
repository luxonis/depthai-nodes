import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

MANUAL_SCRIPT = Path(__file__).with_name("manual.py")
DOWNLOAD_SCRIPT = Path(__file__).with_name("download_model.py")
MODEL_PREPARATION_TIMEOUT = 120
PIPELINE_TIMEOUT = 120


def prepare_model(
    model: str | None,
    platform: str,
    *,
    nn_archive_path: str | None = None,
    native_parsers: bool = False,
) -> str:
    source = model or nn_archive_path
    with TemporaryDirectory(prefix="depthai-e2e-model-") as directory:
        result_path = Path(directory) / "archive-path.txt"
        command = [
            sys.executable,
            str(DOWNLOAD_SCRIPT),
            "--platform",
            platform,
            "--output",
            str(result_path),
        ]
        if model:
            command.extend(["--model", model])
        else:
            command.extend(["--nn-archive", str(nn_archive_path)])
        if native_parsers:
            command.append("--native-parsers")
        try:
            subprocess.run(command, check=True, timeout=MODEL_PREPARATION_TIMEOUT)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"Model preparation timed out after {MODEL_PREPARATION_TIMEOUT}s "
                f"for {source} on {platform}; pipeline was not started."
            )
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 8:
                pytest.skip(result_path.read_text(encoding="utf-8"))
            pytest.fail(
                f"Model preparation failed for {source} on {platform} "
                f"(exit code {exc.returncode}); pipeline was not started."
            )
        return result_path.read_text(encoding="utf-8")


def get_platforms(platform: str) -> list[tuple[str, str]]:
    rvc2_ip = os.getenv("RVC2_IP", "")
    rvc4_ip = os.getenv("RVC4_IP", "")

    platforms = [(rvc2_ip, "RVC2"), (rvc4_ip, "RVC4")]
    if platform.lower() == "rvc2":
        return [(rvc2_ip, "RVC2")]
    if platform.lower() == "rvc4":
        return [(rvc4_ip, "RVC4")]
    if platform.lower() not in {"", "both"}:
        raise ValueError(f"Unknown test platform: {platform}")
    return platforms


def run_pipeline(
    IP: str,
    ip_platform: str,
    nn_archive_path: str | None,
    model: str | None,
    *,
    native_parsers: bool = False,
) -> None:
    if not (nn_archive_path or model):
        raise ValueError("You have to pass either an NN archive path or a model")

    if model and ("xfeat" in model or "convnext:large-" in model):
        pytest.skip(f"The model {model} is not supported in this test.")
    nn_archive_path = prepare_model(
        model,
        ip_platform,
        nn_archive_path=nn_archive_path,
        native_parsers=native_parsers,
    )

    time.sleep(10)

    print(
        f"Testing model {model} from NN archive {nn_archive_path} on device with "
        f"IP {IP} ({ip_platform}); native parsers: {native_parsers}",
        flush=True,
    )

    command = [sys.executable, str(MANUAL_SCRIPT), "-nn", str(nn_archive_path)]
    if IP:
        command.extend(["-ip", IP])
    if native_parsers:
        command.append("--native-parsers")

    try:
        subprocess.run(command, check=True, timeout=PIPELINE_TIMEOUT)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 5:
            pytest.fail(f"Selected archive for {model} does not support {ip_platform}.")
        if exc.returncode == 6:
            pytest.fail(f"Can't connect to the device with IP/mxid: {IP}")
        if exc.returncode == 8:
            pytest.fail(
                f"Selected model {model} is not supported by this pipeline test."
            )
        if exc.returncode == 9:
            pytest.fail(
                f"Couldn't load NN archive {nn_archive_path} for model {model}."
            )
        if exc.returncode == 10:
            pytest.fail(
                f"A node failed on the {ip_platform} device for model {model}; "
                "see the device error above."
            )
        raise RuntimeError("Pipeline crashed.") from exc
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"Pipeline timed out after {PIPELINE_TIMEOUT}s on {ip_platform} "
            f"using local NN archive {nn_archive_path}."
        )
