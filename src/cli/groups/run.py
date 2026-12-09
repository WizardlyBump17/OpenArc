"""
Run command - Start the server and load a model in one step.

`openarc run` is a composition of `openarc serve start` and `openarc add`: it
writes the model entry (all model flags are identical to `openarc add`), then
starts the server with that model queued for automatic startup loading via
OPENARC_STARTUP_MODELS, so serving and loading happen in a single foreground
process (Ctrl+C to stop).
"""
import os

import click
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import cli, console
from ..modules.config_options import option_groups
from .add import _LOAD_OPTIONS, add_command_options, build_model_entry
from .serve import _startup_context_window_warning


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
@add_command_options
def run(ctx, host, port, use_api_key, verbose,
        model_path, model_name, engine, model_type, device, runtime_config,
        cache_dir, draft_model_path, draft_device, num_assistant_tokens,
        assistant_confidence_threshold, tool_call_parser, context_window,
        **config_values):
    """- Start the OpenArc server, add a model, and load it on startup.

    \b
    Takes the server flags from `openarc serve start` (--host, --port,
    --use-api-key, --verbose) plus every `openarc add` model flag
    (--model-name, --model-path, --engine, --model-type, --device, ...).
    The model entry is written to the config file, then the server starts
    in the foreground with that model auto-loaded (Ctrl+C to stop).

    \b
    Examples:
        openarc run --host 0.0.0.0 --port 8000 --model-name test --model-path /path/to/model/ --engine ovgenai --device GPU --model-type vlm
    """
    from ..modules.launch_server import start_server

    # config.yaml is never rewritten here beyond the model entry: it is
    # hand-authored and may carry comments and ${VAR} references that a YAML
    # round-trip would destroy.
    console.print(f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    # Add the model (same validation + entry shape as `openarc add`).
    entry = build_model_entry(
        ctx, model_path, model_name, engine, model_type, device, runtime_config,
        cache_dir, draft_model_path, draft_device, num_assistant_tokens,
        assistant_confidence_threshold, tool_call_parser, context_window,
        config_values,
    )
    ctx.obj.server_config.save_model_entry(model_name, entry)
    console.print(f"[green]Model configuration saved:[/green] {model_name}")

    # Queue the model for startup loading, exactly like `serve start --lm`.
    os.environ["OPENARC_STARTUP_MODELS"] = model_name
    console.print(f"[blue]Models to load on startup:[/blue] {model_name}\n")

    # Same over-large context_window pre-flight `serve start` runs, so the
    # operator sees the warning in the foreground before the server blocks.
    warning = _startup_context_window_warning(ctx.obj.server_config, model_name)
    if warning:
        console.print(f"[red bold]{warning}[/red bold]\n")

    if use_api_key:
        if not os.getenv("OPENARC_API_KEY"):
            console.print("[red]Error: You chose to require an API key but OPENARC_API_KEY has not been set.[/red]")
            raise SystemExit(1)
        os.environ["OPENARC_API_KEY_REQUIRED"] = "true"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][green]True[/green] [dim][Clients connecting to the server must authenticate with OPENARC_API_KEY][/dim]")
    else:
        os.environ["OPENARC_API_KEY_REQUIRED"] = "false"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][yellow]False[/yellow] [dim][Clients do not need to authenticate.][/dim]")

    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")
    start_server(host=host, port=port, verbose=verbose)


# Server flags first, then the `openarc add` panels, keyed by the command path
# rich_click matches against.
RICH_CLICK_OPTION_GROUPS["*run"] = [
    {
        "name": "server",
        "options": [
            "help",
            "host",
            "port",
            "use_api_key",
            "verbose",
        ],
    },
] + option_groups(_LOAD_OPTIONS)
