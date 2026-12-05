"""
Run command - Start the server, add a model configuration, and load that model.
"""
import os

import click

# rich_click's package namespace falls through to click for unknown names, so
# the globals module is imported directly. Mutating its dict in place is what
# RichHelpConfiguration.load_from_globals() reads.
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import cli, console
from ..modules.config_options import option_groups
from ..modules.load_options import LOAD_OPTION_NAMES, build_model_entry, load_options, startup_context_window_warning
from ..modules.serve_start import configure_api_key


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
@load_options
@click.pass_context
def run(ctx, host, port, use_api_key, verbose, model_path, model_name, engine, model_type, device, runtime_config, cache_dir, draft_model_path, draft_device, num_assistant_tokens, assistant_confidence_threshold, tool_call_parser, context_window, **config_values):
    """- Start the OpenArc server, add a model configuration to the config file, and load that model.

    Combines 'openarc add' and 'openarc serve start --load-models' in one
    command. The model entry is written to the config file like 'openarc add',
    then the server starts on --host/--port and loads it on startup.

    Examples:
        openarc run --model-name Test --model-path /path/to/model/ --engine ovgenai --model-type vlm --device GPU
        openarc run --host 0.0.0.0 --port 8000 --model-name Test --model-path /path/to/model/ --engine ovgenai --model-type vlm --device GPU
    """
    from ..modules.launch_server import start_server

    console.print(f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    entry = build_model_entry(
        model_path=model_path,
        model_name=model_name,
        engine=engine,
        model_type=model_type,
        device=device,
        runtime_config=runtime_config,
        cache_dir=cache_dir,
        draft_model_path=draft_model_path,
        draft_device=draft_device,
        num_assistant_tokens=num_assistant_tokens,
        assistant_confidence_threshold=assistant_confidence_threshold,
        tool_call_parser=tool_call_parser,
        context_window=context_window,
        config_values=config_values,
    )
    if entry is None:
        ctx.exit(1)

    if ctx.obj.server_config.model_exists(model_name):
        console.print(f"[yellow]Warning: '{model_name}' is already in the config and will be overwritten.[/yellow]")

    ctx.obj.server_config.save_model_entry(model_name, entry)
    console.print(f"[green]Model configuration saved:[/green] {model_name}")

    # Warn up-front (foreground) for a pinned context_window larger than the
    # model's real max_position_embeddings; register_load logs the same
    # warning on the server side when the startup load runs.
    warning = startup_context_window_warning(ctx.obj.server_config, model_name)
    if warning:
        console.print(f"[red bold]{warning}[/red bold]\n")

    configure_api_key(use_api_key)

    os.environ["OPENARC_STARTUP_MODELS"] = model_name
    console.print(f"[blue]Model to load on startup:[/blue] {model_name}\n")

    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")
    start_server(host=host, port=port, verbose=verbose)


# Same config.yaml-key panels as `openarc add`, with a server panel first for
# the flags this command borrows from `openarc serve start`.
RICH_CLICK_OPTION_GROUPS["*run"] = [
    {"name": "server", "options": ["host", "port", "use_api_key", "verbose"]},
] + option_groups(["help", *LOAD_OPTION_NAMES])
