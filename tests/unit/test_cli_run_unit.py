"""Tests for the `openarc run` command.

`openarc run` combines `openarc add`, `openarc serve start`, and loading the
model: it saves the model configuration, starts the server with the model
queued for startup, and exits non-zero if the model fails to load.
"""
import os

import pytest
from click.testing import CliRunner

from src.cli import cli


@pytest.fixture
def model_dir(tmp_path):
    """A directory that passes validate_model_path (needs *_model.xml + *_model.bin)."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "weights_model.xml").write_text("<xml/>")
    (d / "weights_model.bin").write_text("bin")
    return d


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    return str(path)


def _run_args(model_dir, config_file, port="18999"):
    return [
        "run",
        "--host", "127.0.0.1",
        "--port", port,
        "--model-name", "test-model",
        "--model-path", str(model_dir),
        "--device", "CPU",
        "--engine", "ovgenai",
        "--model-type", "vlm",
    ]


def test_run_help_lists_add_and_serve_options():
    result = CliRunner().invoke(cli, ["run", "--help"], terminal_width=160)
    assert result.exit_code == 0, result.output
    # server flags from `serve start`
    for flag in ("--host", "--port", "--use-api-key", "--verbose"):
        assert flag in result.output
    # model flags from `add`
    for flag in ("--model-name", "--model-path", "--engine", "--model-type",
                 "--device", "--runtime-config", "--cache-dir", "--context-window"):
        assert flag in result.output
    # contract-derived flags
    assert "--temperature" in result.output


def test_run_saves_model_entry_and_starts_server(model_dir, config_file, monkeypatch):
    """The command saves the config and launches the server with the model queued."""
    monkeypatch.setenv("OPENARC_CONFIG_FILE", config_file)

    calls = {}

    def fake_start_server(host, port, verbose=0):
        calls["host"] = host
        calls["port"] = port
        calls["startup_models"] = os.environ.get("OPENARC_STARTUP_MODELS")
        calls["fail_on_load"] = os.environ.get("OPENARC_FAIL_ON_MODEL_LOAD_ERROR")
        return None

    monkeypatch.setattr("src.cli.groups.run.start_server", fake_start_server)

    result = CliRunner().invoke(cli, _run_args(model_dir, config_file))
    assert result.exit_code == 0, result.output

    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 18999
    assert calls["startup_models"] == "test-model"
    assert calls["fail_on_load"] == "true"

    # The model entry was persisted, in the same shape `openarc add` writes.
    import yaml

    saved = yaml.safe_load(open(config_file))
    entry = saved["models"]["test-model"]
    assert entry["load_config"]["model_name"] == "test-model"
    assert entry["load_config"]["model_path"] == str(model_dir)
    assert entry["load_config"]["engine"] == "ovgenai"
    assert entry["load_config"]["model_type"] == "vlm"
    assert entry["load_config"]["device"] == "CPU"
    # llm/vlm get an automatic model cache like `openarc add`
    assert "CACHE_DIR" in entry["runtime_config"]


def test_run_exits_non_zero_when_model_load_fails(model_dir, config_file, monkeypatch):
    """A failed startup model load shuts the server down and exits 1."""
    monkeypatch.setenv("OPENARC_CONFIG_FILE", config_file)

    def fake_start_server(host, port, verbose=0):
        # Simulate the lifespan recording the failure and shutting down.
        os.environ["OPENARC_RUN_LOAD_FAILED"] = "true"
        return None

    monkeypatch.setattr("src.cli.groups.run.start_server", fake_start_server)

    result = CliRunner().invoke(cli, _run_args(model_dir, config_file))
    assert result.exit_code == 1
    assert "failed to load during startup" in result.output


def test_run_rejects_invalid_model_path(model_dir, config_file, monkeypatch):
    monkeypatch.setenv("OPENARC_CONFIG_FILE", config_file)

    args = _run_args(model_dir, config_file)
    args[args.index("--model-path") + 1] = str(model_dir / "nonexistent")

    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert "Model file check failed" in result.output


def test_run_rejects_flag_invalid_for_model_type(model_dir, config_file, monkeypatch):
    """Contract flags that do not apply to the model type are rejected."""
    monkeypatch.setenv("OPENARC_CONFIG_FILE", config_file)

    args = _run_args(model_dir, config_file) + ["--guidance-scale", "3.0"]

    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert "do not apply to model_type" in result.output


def test_run_requires_api_key_when_flag_set(model_dir, config_file, monkeypatch):
    monkeypatch.setenv("OPENARC_CONFIG_FILE", config_file)
    monkeypatch.delenv("OPENARC_API_KEY", raising=False)

    args = _run_args(model_dir, config_file) + ["--use-api-key"]

    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1
    assert "OPENARC_API_KEY has not been set" in result.output
    # The failure happens before anything is written.
    assert not os.path.exists(config_file)