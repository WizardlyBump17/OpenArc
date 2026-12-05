"""
Serve command group - Start the OpenArc server.
"""
import os

import click

from ..main import cli, console
from ..modules.load_options import startup_context_window_warning
from ..modules.serve_start import configure_api_key


@cli.group()
def serve():
    """
    - Start the OpenArc server.
    """
    pass


@serve.command("start")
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
@click.option("--load-models", "--lm",
              required=False,
              help="Load models on startup. Specify once followed by space-separated model names.")
@click.option("--use-api-key", is_flag=True, default=False,
              help="Require OPENARC_API_KEY for all requests.")
@click.option("-v", "--verbose", count=True, default=0,
              help="Increase verbosity: -v warnings, -vv info + HTTP requests, -vvv debug, -vvvv debug incl. third-party libraries.")
@click.argument('startup_models', nargs=-1, required=False)
@click.pass_context
def start(ctx, host, port, load_models, use_api_key, verbose, startup_models):
    """
    - 'start' reads --host and --port from config or defaults to 0.0.0.0:8000

    Examples:
        openarc serve start
        openarc serve start --load-models model1 model2
        openarc serve start --lm Dolphin-X1 kokoro whisper
    """
    from ..modules.launch_server import start_server

    # config.yaml is never rewritten here: it is hand-authored and may carry
    # comments and ${VAR} references that a YAML round-trip would destroy.
    console.print(f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    # Handle startup models
    models_to_load = []
    if load_models:
        models_to_load.append(load_models)
    if startup_models:
        models_to_load.extend(startup_models)

    if models_to_load:
        saved_model_names = ctx.obj.server_config.get_model_names()
        missing = [m for m in models_to_load if m not in saved_model_names]

        if missing:
            console.print("[yellow]Warning: Models not in config (will be skipped):[/yellow]")
            for m in missing:
                console.print(f"   • {m}")
            console.print("[dim]Use 'openarc list' to see saved configurations.[/dim]\n")

        os.environ["OPENARC_STARTUP_MODELS"] = ",".join(models_to_load)
        console.print(f"[blue]Models to load on startup:[/blue] {', '.join(models_to_load)}\n")

        # Warn up-front (foreground) for startup models that pin an over-large
        # context_window; register_load logs the same warning on the server side.
        # Models missing from the config are already flagged above and skipped.
        for name in models_to_load:
            if name in missing:
                continue
            warning = startup_context_window_warning(ctx.obj.server_config, name)
            if warning:
                console.print(f"[red bold]{warning}[/red bold]\n")

    configure_api_key(use_api_key)

    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")
    start_server(host=host, port=port, verbose=verbose)
