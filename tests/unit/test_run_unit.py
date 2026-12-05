"""`openarc run` combines `openarc add` and `openarc serve start`.

Covered here:
- the command exposes both the server flags and the add flags (contract ones
  included);
- a successful run persists the model entry to config.yaml exactly like
  `openarc add`, exports OPENARC_STARTUP_MODELS with the new model first,
  and hands host/port/verbose to start_server;
- extra startup models ride along via --load-models / positional arguments;
- a malformed --model-path aborts before the server starts.
"""

import os
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from src.cli import cli


def _make_model_dir(parent: Path, name: str) -> Path:
    """A directory that passes validate_model_path (IR file-name check)."""
    d = parent / name
    d.mkdir(parents=True)
    (d / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (d / "openvino_model.bin").write_text("weights", encoding="utf-8")
    return d


@pytest.fixture
def runner_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Isolated config file + a start_server spy; returns (args helper)."""
    monkeypatch.setenv("OPENARC_CONFIG_FILE", str(tmp_path / "config.yaml"))
    monkeypatch.delenv("OPENARC_STARTUP_MODELS", raising=False)
    monkeypatch.delenv("OPENARC_API_KEY_REQUIRED", raising=False)

    calls = []

    def fake_start_server(host="0.0.0.0", port=8001, reload=False, verbose=0):
        calls.append({"host": host, "port": port, "verbose": verbose})

    monkeypatch.setattr("src.cli.modules.launch_server.start_server", fake_start_server)
    return tmp_path, calls


def test_run_help_exposes_server_and_model_flags():
    result = CliRunner().invoke(cli, ["run", "--help"])
    assert result.exit_code == 0, result.output
    for flag in ("--host", "--port", "--use-api-key", "--model-name",
                 "--model-path", "--engine", "--model-type", "--device",
                 "--runtime-config", "--context-window", "--temperature"):
        assert flag in result.output, f"{flag} missing from run --help"


def test_run_writes_entry_and_starts_server(runner_env):
    tmp_path, calls = runner_env
    model_dir = _make_model_dir(tmp_path, "model")

    result = CliRunner().invoke(cli, [
        "run",
        "--host", "127.0.0.1", "--port", "8123",
        "--model-name", "test",
        "--model-path", str(model_dir),
        "--device", "CPU",
        "--engine", "ovgenai",
        "--model-type", "llm",
    ])
    assert result.exit_code == 0, result.output

    # The entry lands in config.yaml exactly as `openarc add` would write it.
    config = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    entry = config["models"]["test"]
    load_config = entry["load_config"]
    assert load_config["model_name"] == "test"
    assert load_config["model_path"] == str(model_dir)
    assert load_config["model_type"] == "llm"
    assert load_config["engine"] == "ovgenai"
    assert load_config["device"] == "CPU"
    # llm entries always get a model cache next to the IR.
    assert entry["runtime_config"]["CACHE_DIR"] == str(model_dir / "model_cache")

    # The server is told to load the model at startup, unauthenticated.
    assert os.environ["OPENARC_STARTUP_MODELS"] == "test"
    assert os.environ["OPENARC_API_KEY_REQUIRED"] == "false"

    assert calls == [{"host": "127.0.0.1", "port": 8123, "verbose": 0}]


def test_run_loads_extra_startup_models(runner_env):
    tmp_path, calls = runner_env
    model_dir = _make_model_dir(tmp_path, "model")

    result = CliRunner().invoke(cli, [
        "run",
        "--model-name", "test",
        "--model-path", str(model_dir),
        "--device", "CPU",
        "--engine", "ovgenai",
        "--model-type", "llm",
        "--load-models", "extra1",
        "extra2",
    ])
    assert result.exit_code == 0, result.output
    # The added model is always first; unknown saved models are flagged.
    assert os.environ["OPENARC_STARTUP_MODELS"] == "test,extra1,extra2"
    assert "Models not in config" in result.output
    assert len(calls) == 1


def test_run_rejects_bad_model_path(runner_env):
    tmp_path, calls = runner_env
    missing = tmp_path / "nope"

    result = CliRunner().invoke(cli, [
        "run",
        "--model-name", "test",
        "--model-path", str(missing),
        "--device", "CPU",
        "--engine", "ovgenai",
        "--model-type", "llm",
    ])
    assert result.exit_code != 0
    assert "Model file check failed" in result.output
    assert calls == []
    assert not (tmp_path / "config.yaml").exists()