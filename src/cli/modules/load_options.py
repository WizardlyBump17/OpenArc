"""Shared model-configuration options for ``openarc add`` and ``openarc run``.

Both commands accept the exact same model-configuration flags and must produce
the exact same ``models.<name>`` config.yaml entry. Keeping the option
declarations, the entry builder, and the rich_click help panels in one module
means a new ``--model-*`` flag is declared once and lands on both commands.

The click options are declared in help order here and applied by
``load_options()`` in reverse, because click reverses ``__click_params__`` when
it builds the Command (see config_options.py for the same pattern).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

import click

from .config_options import ConfigOptionError, config_options, resolve_config_values
from ..utils import validate_model_path, resolve_tool_call_parser


class ContextWindowType(click.ParamType):
    """``--context-window`` accepts a positive integer (tokens) or ``auto``.

    Opt-in: when omitted the load config carries no ``context_window``. ``auto``
    reads the model's real max_position_embeddings; a plain integer is advertised
    as-is (and warned if it exceeds that real limit).
    """

    name = "context_window"

    MSG = "must be a positive integer (tokens) or 'auto'"

    def convert(self, value, param, ctx):
        # Raise UsageError directly (not self.fail): ParamType.fail's signature
        # changed between click 8.2 and 8.4, UsageError(message) has not.
        def _fail(extra: str = "") -> NoReturn:
            raise click.UsageError(f"`{value}` {self.MSG} {extra}".strip())

        if value is None:
            return None
        if isinstance(value, bool):
            _fail()
        if isinstance(value, str):
            token = value.strip()
            if token.lower() == "auto":
                return "auto"
            try:
                tokens = int(token)
            except ValueError:
                _fail()
            if tokens <= 0:
                _fail(f"(was {tokens})")
            return tokens
        _fail()


# Hand-declared load_config flags, in help order. Each entry is the argument
# list and keyword arguments of one click.option() call.
_LOAD_OPTION_SPECS: List[tuple] = [
    (
        ('--model-name', '--mn'),
        dict(required=True, help='Public facing name of the model.'),
    ),
    (
        ('--model-path', '--m'),
        dict(required=True, help='Path to OpenVINO IR converted model.'),
    ),
    (
        ('--engine', '--en'),
        dict(
            type=click.Choice(['ovgenai', 'openvino', 'optimum']),
            required=True,
            help='Engine used to load the model (ovgenai, openvino, optimum)',
        ),
    ),
    (
        ('--model-type', '--mt'),
        dict(
            type=click.Choice([
                'llm', 'vlm', 'whisper', 'qwen3_asr', 'kokoro',
                'qwen3_tts_custom_voice', 'qwen3_tts_voice_design', 'qwen3_tts_voice_clone',
                'emb', 'rerank', 'diffusion',
            ]),
            required=True,
            help='Model type (llm, vlm, whisper, qwen3_asr, kokoro, qwen3_tts_custom_voice, qwen3_tts_voice_design, qwen3_tts_voice_clone, emb, rerank, diffusion)',
        ),
    ),
    (
        ('--device', '--d'),
        dict(required=True, help='Device(s) to load the model on.'),
    ),
    (
        ("--runtime-config", "--rtc"),
        dict(
            default=None,
            help='OpenVINO runtime configuration as JSON string (e.g., \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\').\nDocs: https://searchsavior.github.io/OpenArc/configure/#runtime_config',
        ),
    ),
    (
        ('--cache-dir', '--cd'),
        dict(
            required=False,
            default=None,
            help='Directory for the OpenVINO model cache. Caching compiled model blobs here speeds up subsequent loads of this model. Relative paths are resolved against the config file, like --model-path.',
        ),
    ),
    (
        ('--draft-model-path', '--dmp'),
        dict(
            required=False,
            default=None,
            help='Path to draft model for speculative decoding.',
        ),
    ),
    (
        ('--draft-device', '--dd'),
        dict(required=False, default=None, help='Draft model device.'),
    ),
    (
        ('--num-assistant-tokens', '--nat'),
        dict(
            required=False,
            default=None,
            type=int,
            help='Number of tokens draft model generates per step.',
        ),
    ),
    (
        ('--assistant-confidence-threshold', '--act'),
        dict(
            required=False,
            default=None,
            type=float,
            help='Confidence threshold for accepting draft tokens.',
        ),
    ),
    (
        ('--tool-call-parser',),
        dict(
            type=click.Choice(['qwen35', 'hermes', 'gemma4', 'museglimmer']),
            required=False,
            default=None,
            help='Tool-call output format for this model (qwen35 XML, hermes JSON, gemma4 call syntax, or museglimmer Harmony atem). llm/vlm only; required for tool calling.',
        ),
    ),
    (
        ('--context-window', '--cw'),
        dict(
            type=ContextWindowType(),
            required=False,
            default=None,
            help='Opt-in context window (tokens) advertised for this model in the /v1/models response '
            '(as the OpenAI-standard context_window field and as meta.n_ctx) so clients can size their '
            "conversation (e.g. for auto-compaction). Omit to leave it unset (nothing is advertised). "
            "Use 'auto' to advertise the model's own max_position_embeddings read from config.json, "
            "or a positive integer to advertise that value as-is; a pinned integer larger than the "
            "model's real max_position_embeddings triggers a loud warning on `openarc serve`/`openarc load`.",
        ),
    ),
]

# Destination names of the hand-declared load_config flags (the dest click
# derives from the long flag), for rich_click's OPTION_GROUPS load_config
# panel. Commands add "help" themselves.
LOAD_OPTION_NAMES: List[str] = [
    params[0].lstrip("-").replace("-", "_") for params, _ in _LOAD_OPTION_SPECS
]


def load_options(command):
    """Attach every model-configuration option to a command.

    Adds the contract-derived flags from ``config_options`` plus every
    hand-declared load_config flag, in help order.
    """
    command = config_options(command)
    for params, kwargs in reversed(_LOAD_OPTION_SPECS):
        command = click.option(*params, **kwargs)(command)
    return command


def build_model_entry(
    model_path: str,
    model_name: str,
    engine: str,
    model_type: str,
    device: str,
    runtime_config: Optional[str],
    cache_dir: Optional[str],
    draft_model_path: Optional[str],
    draft_device: Optional[str],
    num_assistant_tokens: Optional[int],
    assistant_confidence_threshold: Optional[float],
    tool_call_parser: Optional[str],
    context_window: Optional[Any],
    config_values: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Validate the model flags and build a full ``models.<name>`` config entry.

    Returns the entry ready for ``ServerConfig.save_model_entry``, or ``None``
    after printing the errors for a flag that failed validation.
    """
    from ..main import console

    # Validate model path
    if not validate_model_path(model_path):
        console.print(f"[red]Model file check failed! {model_path} does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model.[/red]")
        return None

    # Parse runtime_config if provided
    parsed_runtime_config = {}
    if runtime_config:
        try:
            parsed_runtime_config = json.loads(runtime_config)
            if not isinstance(parsed_runtime_config, dict):
                console.print(f"[red]Error: runtime_config must be a JSON object (dictionary), got {type(parsed_runtime_config).__name__}[/red]")
                console.print('[yellow]Example format: \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\'[/yellow]')
                return None
        except json.JSONDecodeError as e:
            console.print(f"[red]Error parsing runtime_config JSON:[/red] {e}")
            console.print('[yellow]Example format: \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\'[/yellow]')
            return None
    # llm/vlm always get a model cache: compiled blobs live alongside the IR.
    # An explicit CACHE_DIR in --runtime-config wins. Resolved to an absolute
    # path here because runtime_config values are passed to OpenVINO verbatim,
    # unlike model_path they are not resolved against the config file.
    if model_type in ("llm", "vlm"):
        parsed_runtime_config.setdefault(
            "CACHE_DIR", str((Path(model_path) / "model_cache").resolve())
        )

    # Route the contract-flagged values into their blocks. Validation happens
    # against the contracts themselves, so a bad value is caught here rather
    # than at model load time.
    try:
        scheduler_config, blocks = resolve_config_values(model_type, config_values)
    except ConfigOptionError as e:
        console.print("[red]Error: invalid model configuration options:[/red]")
        console.print(e)
        return None

    entry = {
        "load_config": {
            "model_name": model_name,
            "model_path": model_path,
            "model_type": model_type,
            "engine": engine,
            "device": device,
        }
    }

    # runtime_config / scheduler_config and the request-default blocks are all
    # siblings of load_config, matching the canonical config.yaml shape.
    if parsed_runtime_config:
        entry["runtime_config"] = parsed_runtime_config
    if scheduler_config:
        entry["scheduler_config"] = scheduler_config
    for block_name, payload in blocks.items():
        entry[block_name] = payload

    # Store the cache directory (resolved relative to the config file at load time)
    if cache_dir:
        entry["load_config"]["cache_dir"] = cache_dir

    # Add speculative decoding options if provided
    if draft_model_path:
        if not validate_model_path(draft_model_path):
            console.print(f"[red]Model file check failed! {draft_model_path} does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model.[/red]")
            return None
        entry["load_config"]["draft_model_path"] = draft_model_path
    if draft_device:
        entry["load_config"]["draft_device"] = draft_device
    if num_assistant_tokens is not None:
        entry["load_config"]["num_assistant_tokens"] = num_assistant_tokens
    if assistant_confidence_threshold is not None:
        entry["load_config"]["assistant_confidence_threshold"] = assistant_confidence_threshold

    if tool_call_parser:
        entry["load_config"]["tool_call_parser"] = tool_call_parser
    else:
        entry["load_config"]["tool_call_parser"] = resolve_tool_call_parser(model_path)

    if context_window is not None:
        entry["load_config"]["context_window"] = context_window

    return entry


def startup_context_window_warning(server_config, name: str) -> Optional[str]:
    """Mirror the server-side check up-front so a pinned context_window larger
    than the real max_position_embeddings is warned about in the foreground.
    Advertisement-only; returns None (unset / "auto" / a config that can't be
    resolved) when there is nothing to warn about."""
    from src.server.utils.context import check_context_window_exceeded

    try:
        load_config = server_config.get_model_load_config(name)
    except Exception:
        return None
    if load_config is None:
        return None
    return check_context_window_exceeded(
        load_config.model_name,
        load_config.model_path,
        load_config.context_window,
    )
