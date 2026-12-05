"""`openarc run` adds the model to the config and starts the server with it loaded."""

import os

import pytest
import yaml
from click.testing import CliRunner

from src.cli import cli
from src.cli.modules import launch_server


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    # validate_model_path() looks for *_model.xml and *_model.bin.
    (d / "fake_model.xml").write_text("<net/>")
    (d / "fake_model.bin").write_bytes(b"")
    return d


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    monkeypatch.setenv("OPENARC_CONFIG_FILE", str(config))
    return config


@pytest.fixture
def fake_start_server(monkeypatch):
    calls = []

    def _fake(host="0.0.0.0", port=8000, reload=False, verbose=0):
        calls.append({"host": host, "port": port, "verbose": verbose})

    monkeypatch.setattr(launch_server, "start_server", _fake)
    return calls


@pytest.fixture
def clean_startup_models(monkeypatch):
    # Seed the value through monkeypatch so teardown cleans it even though
    # `openarc run` sets it directly via os.environ.
    monkeypatch.setenv("OPENARC_STARTUP_MODELS", "sentinel")


def _run_cli(args, model_dir):
    return CliRunner().invoke(cli, [
        "run",
        "--model-name", "Test",
        "--model-path", str(model_dir),
        "--engine", "ovgenai",
        "--model-type", "vlm",
        "--device", "GPU",
        *args,
    ])


def test_run_saves_entry_sets_startup_models_and_starts_server(config_file, model_dir, monkeypatch, fake_start_server, clean_startup_models):
    result = _run_cli(["--host", "127.0.0.1", "--port", "8123"], model_dir)
    assert result.exit_code == 0, result.output

    # The server was started in-process with the requested bind address.
    assert fake_start_server == [{"host": "127.0.0.1", "port": 8123, "verbose": 0}]

    # The model was loaded via the same startup mechanism `serve start` uses.
    assert os.environ["OPENARC_STARTUP_MODELS"] == "Test"
    assert os.environ["OPENARC_API_KEY_REQUIRED"] == "false"

    entry = yaml.safe_load(config_file.read_text())["models"]["Test"]
    assert entry["load_config"] == {
        "model_name": "Test",
        "model_path": str(model_dir),
        "model_type": "vlm",
        "engine": "ovgenai",
        "device": "GPU",
        "tool_call_parser": None,
    }
    # vlm gets a model cache next to the IR, like `openarc add`.
    assert entry["runtime_config"]["CACHE_DIR"].endswith("model_cache")


def test_run_overwrites_existing_entry_with_warning(config_file, model_dir, monkeypatch, fake_start_server, clean_startup_models):
    first = _run_cli([], model_dir)
    assert first.exit_code == 0, first.output

    second = CliRunner().invoke(cli, [
        "run",
        "--model-name", "Test",
        "--model-path", str(model_dir),
        "--engine", "ovgenai",
        "--model-type", "vlm",
        "--device", "CPU",
    ])
    assert second.exit_code == 0, second.output
    assert "overwritten" in second.output
    entry = yaml.safe_load(config_file.read_text())["models"]["Test"]
    assert entry["load_config"]["device"] == "CPU"


def test_run_requires_add_flags(config_file, monkeypatch, fake_start_server, clean_startup_models):
    result = CliRunner().invoke(cli, ["run", "--model-name", "Test"])
    assert result.exit_code == 2
    assert fake_start_server == []
    # The failed invocation must not have reached the startup-model step.
    assert os.environ["OPENARC_STARTUP_MODELS"] == "sentinel"


def test_run_help_shows_server_and_model_options():
    result = CliRunner().invoke(cli, ["run", "--help"], terminal_width=160)
    assert result.exit_code == 0, result.output
    for flag in ["--host", "--port", "--use-api-key", "--model-name", "--model-path", "--engine", "--model-type", "--device"]:
        assert flag in result.output
