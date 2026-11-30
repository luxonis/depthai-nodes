import json
import textwrap
from types import SimpleNamespace

import pytest

from tests.end_to_end import pipeline_runner


@pytest.fixture
def subprocess_environment(tmp_path, monkeypatch):
    """Exercise real subprocesses with a fake Zoo and pipeline boundary."""
    (tmp_path / "depthai.py").write_text(
        textwrap.dedent(
            """
            import json
            import os
            import time
            from pathlib import Path

            class NNModelDescription:
                def __init__(self, model, platform):
                    self.model = model
                    self.platform = platform

            def getModelFromZoo(description, useCached, progressFormat):
                directory = Path(os.environ["E2E_TEST_DIRECTORY"])
                (directory / "download.json").write_text(json.dumps({
                    "model": description.model,
                    "platform": description.platform,
                    "use_cached": useCached,
                }))
                print("Zoo progress output stays separate from the archive path.")
                time.sleep(float(os.environ.get("E2E_DOWNLOAD_DELAY", "0")))
                if os.environ.get("E2E_DOWNLOAD_ERROR"):
                    raise RuntimeError("Zoo request failed")
                archive = directory / "model archive.tar.xz"
                archive.write_text("archive")
                return archive

            def NNArchive(path):
                if os.environ.get("E2E_INVALID_ARCHIVE"):
                    raise ValueError("Invalid archive")
                assert Path(path).read_text() == "archive"

            def Device(*args, **kwargs):
                raise AssertionError("Model preparation must not open a device")
            """
        ),
        encoding="utf-8",
    )
    pipeline = tmp_path / "pipeline.py"
    pipeline.write_text(
        textwrap.dedent(
            """
            import json
            import os
            import sys
            import time
            from pathlib import Path

            directory = Path(os.environ["E2E_TEST_DIRECTORY"])
            (directory / "pipeline.json").write_text(json.dumps(sys.argv[1:]))
            archive_path = sys.argv[sys.argv.index("-nn") + 1]
            assert Path(archive_path).is_file()
            assert "-m" not in sys.argv
            time.sleep(float(os.environ.get("E2E_PIPELINE_DELAY", "0")))
            sys.exit(int(os.environ.get("E2E_PIPELINE_EXIT", "0")))
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("E2E_TEST_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(pipeline_runner, "MANUAL_SCRIPT", pipeline)
    monkeypatch.setattr(pipeline_runner, "time", SimpleNamespace(sleep=lambda _: None))
    return tmp_path


@pytest.mark.parametrize("platform", ["RVC2", "RVC4"])
@pytest.mark.parametrize("native_parsers", [False, True])
def test_download_then_run_local_archive(
    subprocess_environment, platform, native_parsers
):
    directory = subprocess_environment
    pipeline_runner.run_pipeline(
        "device-address",
        platform,
        None,
        "team/model:version",
        native_parsers=native_parsers,
    )

    assert json.loads((directory / "download.json").read_text()) == {
        "model": "team/model:version",
        "platform": platform,
        "use_cached": False,
    }
    expected = [
        "-nn",
        str(directory / "model archive.tar.xz"),
        "-ip",
        "device-address",
    ]
    if native_parsers:
        expected.append("--native-parsers")
    assert json.loads((directory / "pipeline.json").read_text()) == expected


def test_local_archive_bypasses_zoo(subprocess_environment, monkeypatch):
    directory = subprocess_environment
    archive = directory / "local.tar.xz"
    archive.write_text("archive")
    monkeypatch.setenv("E2E_DOWNLOAD_ERROR", "1")

    pipeline_runner.run_pipeline("", "RVC4", str(archive), None)

    assert not (directory / "download.json").exists()
    assert json.loads((directory / "pipeline.json").read_text()) == [
        "-nn",
        str(archive),
    ]


@pytest.mark.parametrize("failure", ["E2E_DOWNLOAD_ERROR", "E2E_INVALID_ARCHIVE"])
def test_preparation_failure_does_not_start_pipeline(
    subprocess_environment, monkeypatch, failure
):
    monkeypatch.setenv(failure, "1")
    with pytest.raises(pytest.fail.Exception, match="Model preparation failed"):
        pipeline_runner.run_pipeline("device-address", "RVC4", None, "model:version")

    assert not (subprocess_environment / "pipeline.json").exists()


def test_preparation_timeout_does_not_start_pipeline(
    subprocess_environment, monkeypatch
):
    monkeypatch.setattr(pipeline_runner, "MODEL_PREPARATION_TIMEOUT", 1)
    monkeypatch.setenv("E2E_DOWNLOAD_DELAY", "30")
    with pytest.raises(pytest.fail.Exception, match="Model preparation timed out"):
        pipeline_runner.run_pipeline("device-address", "RVC4", None, "model:version")

    assert not (subprocess_environment / "pipeline.json").exists()
    assert not (subprocess_environment / "model archive.tar.xz").exists()


def test_pipeline_timeout_is_distinct(subprocess_environment, monkeypatch):
    monkeypatch.setattr(pipeline_runner, "PIPELINE_TIMEOUT", 1)
    monkeypatch.setenv("E2E_PIPELINE_DELAY", "30")
    with pytest.raises(pytest.fail.Exception, match="Pipeline timed out"):
        pipeline_runner.run_pipeline("device-address", "RVC4", None, "model:version")

    assert (subprocess_environment / "pipeline.json").exists()


def test_download_time_does_not_consume_pipeline_budget(
    subprocess_environment, monkeypatch
):
    monkeypatch.setattr(pipeline_runner, "MODEL_PREPARATION_TIMEOUT", 3)
    monkeypatch.setattr(pipeline_runner, "PIPELINE_TIMEOUT", 3)
    monkeypatch.setenv("E2E_DOWNLOAD_DELAY", "2")
    monkeypatch.setenv("E2E_PIPELINE_DELAY", "2")

    pipeline_runner.run_pipeline("device-address", "RVC4", None, "model:version")

    assert (subprocess_environment / "pipeline.json").exists()


@pytest.mark.parametrize("model", ["xfeat:version", "convnext:version"])
def test_known_unsupported_models_skip_before_download(subprocess_environment, model):
    with pytest.raises(pytest.skip.Exception, match="not supported"):
        pipeline_runner.run_pipeline("device-address", "RVC4", None, model)

    assert not (subprocess_environment / "download.json").exists()
    assert not (subprocess_environment / "pipeline.json").exists()


def test_invalid_local_archive_fails_instead_of_skipping(
    subprocess_environment, monkeypatch
):
    archive = subprocess_environment / "local.tar.xz"
    archive.write_text("invalid archive")
    monkeypatch.setenv("E2E_PIPELINE_EXIT", "9")

    with pytest.raises(pytest.fail.Exception, match="Couldn't load NN archive"):
        pipeline_runner.run_pipeline("device-address", "RVC4", str(archive), None)


@pytest.mark.parametrize("exit_code", [5, 8])
def test_unsupported_pipeline_still_skips(
    subprocess_environment, monkeypatch, exit_code
):
    monkeypatch.setenv("E2E_PIPELINE_EXIT", str(exit_code))

    with pytest.raises(pytest.skip.Exception, match="not supported"):
        pipeline_runner.run_pipeline("device-address", "RVC4", None, "model:version")
