import subprocess
from unittest.mock import Mock

import pytest

from tests.end_to_end import pipeline_runner


@pytest.mark.parametrize("model", [None, "dncnn3:320x240"])
@pytest.mark.parametrize("exit_code", [5, 8, 9, 10])
def test_pipeline_failure_identifies_model_or_archive(
    monkeypatch, capsys, model, exit_code
):
    archive = "dncnn3.rvc4.tar.xz"
    monkeypatch.setattr(pipeline_runner, "prepare_model", Mock(return_value=archive))
    monkeypatch.setattr(pipeline_runner.time, "sleep", Mock())
    error = subprocess.CalledProcessError(exit_code, ["manual.py"])
    monkeypatch.setattr(pipeline_runner.subprocess, "run", Mock(side_effect=error))

    with pytest.raises(pytest.fail.Exception) as failure:
        pipeline_runner.run_pipeline("", "RVC4", None if model else archive, model)

    for message in (capsys.readouterr().out, str(failure.value)):
        assert (model or archive) in message
        assert "model None" not in message
    if exit_code == 10:
        assert "A node failed on RVC4" in str(failure.value)
