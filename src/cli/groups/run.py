"""
Run command - Start the server, add a model, and load it in one step.
"""
import os

import click

from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from .add import ADD_OPTIONS, ContextWindowType, build_model_entry
from ..main import cli, console
from ..modules.config_options import config_options, option_groups
from ..modules.launch_server import start_server


@cli.command()
@click.option("--host", type=str, default="0.0.0.0", show_default=True,
              help="""
              - Host to bind the server to
              """)
@click.option("--port",
              type=int,
              default=8000,
              show_default=True,
              help="""
              - Port to bind the server to
              """)
@click.option("--use-api-key", is_flag=True, default=False,
              help="Require OPENARC_API_KEY for all requests.")
@click.option("-v", "--verbose", count=True, default=0,
              help="Increase verbosity: -v warnings, -vv info + HTTP requests, -vvv debug, -vvvv debug incl. third-party libraries.")
@click.option('--model-name', '--mn',
    required=True,
    help='Public facing name of the model.')
@click.option('--model-path', '--m',
    required=True,
    help='Path to OpenVINO IR converted model.')
@click.option('--engine', '--en',
    type=click.Choice(['ovgenai', 'openvino', 'optimum']),
    required=True,
    help='Engine used to load the model (ovgenai, openvino, optimum)')
@click.option('--model-type', '--mt',
    type=click.Choice([
        'llm', 'vlm', 'whisper', 'qwen3_asr', 'kokoro',
        'qwen3_tts_custom_voice', 'qwen3_tts_voice_design', 'qwen3_tts_voice_clone',
        'emb', 'rerank', 'diffusion',
    ]),
    required=True,
    help='Model type (llm, vlm, whisper, qwen3_asr, kokoro, qwen3_tts_custom_voice, qwen3_tts_voice_design, qwen3_tts_voice_clone, emb, rerank, diffusion)')
@click.option('--device', '--d',
    required=True,
    help='Device(s) to load the model on.')
@click.option("--runtime-config", "--rtc",
    default=None,
    help='OpenVINO runtime configuration as JSON string (e.g., \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\').\nDocs: https://searchsavior.github.io/OpenArc/configure/#runtime_config')
@click.option('--cache-dir', '--cd',
    required=False,
    default=None,
    help='Directory for the OpenVINO model cache. Caching compiled model blobs here speeds up subsequent loads of this model. Relative paths are resolved against the config file, like --model-path.')
@click.option('--draft-model-path', '--dmp',
    required=False,
    default=None,
    help='Path to draft model for speculative decoding.')
@click.option('--draft-device', '--dd',
    required=False,
    default=None,
    help='Draft model device.')
@click.option('--num-assistant-tokens', '--nat',
    required=False,
    default=None,
    type=int,
    help='Number of tokens draft model generates per step.')
@click.option('--assistant-confidence-threshold', '--act',
    required=False,
    default=None,
    type=float,
    help='Confidence threshold for accepting draft tokens.')
@click.option('--tool-call-parser',
    type=click.Choice(['qwen35', 'hermes', 'gemma4', 'museglimmer']),
    required=False,
    default=None,
    help='Tool-call output format for this model (qwen35 XML, hermes JSON, gemma4 call syntax, or museglimmer Harmony atem). llm/vlm only; required for tool calling.')
@click.option('--context-window', '--cw',
    type=ContextWindowType(),
    required=False,
    default=None,
    help='Opt-in context window (tokens) advertised for this model in the /v1/models response '
    '(as the OpenAI-standard context_window field and as meta.n_ctx) so clients can size their '
    "conversation (e.g. for auto-compaction). Omit to leave it unset (nothing is advertised). "
    "Use 'auto' to advertise the model's own max_position_embeddings read from config.json, "
    "or a positive integer to advertise that value as-is; a pinned integer larger than the "
    "model's real max_position_embeddings triggers a loud warning on `openarc serve`/`openarc load`.")
@config_options
@click.pass_context
def run(ctx, host, port, use_api_key, verbose, model_name, model_path, engine, model_type, device, runtime_config, cache_dir, draft_model_path, draft_device, num_assistant_tokens, assistant_confidence_threshold, tool_call_parser, context_window, **config_values):
    """- Start the OpenArc server, add a model, and load it in one step.

    \b
    Equivalent to `openarc add` + `openarc serve start` + `openarc load`, in
    that order: the model configuration is saved to the config file, the
    server starts with the model queued for startup, and the model loads
    during server startup. If the model fails to load the server exits with
    an error.

    \b
    Model defaults (--temperature, --max-tokens, --max-num-seqs, etc.) are
    generated from the pydantic contracts in src/server/schemas/modeling, the
    same as `openarc add`.

    Examples:
        openarc run --host 0.0.0.0 --port 8000 --model-name test --model-path /path/to/model/ --device GPU --engine ovgenai --model-type vlm
    """
    # --- 1. Validate everything before touching the config file ---
    try:
        entry = build_model_entry(
            model_name, model_path, engine, model_type, device, runtime_config,
            cache_dir, draft_model_path, draft_device, num_assistant_tokens,
            assistant_confidence_threshold, tool_call_parser, context_window, config_values,
        )
    except click.UsageError as e:
        console.print(f"[red]{e}[/red]")
        ctx.exit(1)

    if use_api_key and not os.getenv("OPENARC_API_KEY"):
        console.print("[red]Error: You chose to require an API key but OPENARC_API_KEY has not been set.[/red]")
        raise SystemExit(1)

    # --- 2. Save the model configuration (same as `openarc add`) ---
    ctx.obj.server_config.save_model_entry(model_name, entry)
    console.print(f"[green]Model configuration saved:[/green] {model_name}")

    # --- 3. Server options (same as `openarc serve start`) ---
    console.print(f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    os.environ["OPENARC_STARTUP_MODELS"] = model_name
    console.print(f"[blue]Models to load on startup:[/blue] {model_name}\n")

    if use_api_key:
        os.environ["OPENARC_API_KEY_REQUIRED"] = "true"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][green]True[/green] [dim][Clients connecting to the server must authenticate with OPENARC_API_KEY][/dim]")
    else:
        os.environ["OPENARC_API_KEY_REQUIRED"] = "false"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][yellow]False[/yellow] [dim][Clients do not need to authenticate.][/dim]")

    # --- 4. Start the server; the model loads during startup ---
    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")

    # `openarc run` requires its model to load. When the startup load fails the
    # lifespan records OPENARC_RUN_LOAD_FAILED and shuts the server down; here
    # we translate that into a non-zero CLI exit.
    os.environ["OPENARC_FAIL_ON_MODEL_LOAD_ERROR"] = "true"
    try:
        start_server(host=host, port=port, verbose=verbose)
    except KeyboardInterrupt:
        console.print("\n[yellow]Server stopped.[/yellow]")
        return

    if os.environ.get("OPENARC_RUN_LOAD_FAILED") == "true":
        console.print(
            f"[red]Model '{model_name}' failed to load during startup. "
            "Server has shut down.[/red]"
        )
        raise SystemExit(1)


# `run` carries the same flags as `add` plus the server flags, so it gets the
# same help panels. The server flags are hand-declared like ADD_OPTIONS.
_RUN_OPTIONS = [
    "help",
    "host",
    "port",
    "use_api_key",
    "verbose",
    *ADD_OPTIONS[1:],
]
RICH_CLICK_OPTION_GROUPS["*run"] = option_groups(_RUN_OPTIONS)