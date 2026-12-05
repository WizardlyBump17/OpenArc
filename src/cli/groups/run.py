"""
Run command - Add a model to the config and start the server with it loaded.
"""
import click

# rich_click's package namespace falls through to click for unknown names, so
# the globals module is imported directly. Mutating its dict in place is what
# RichHelpConfiguration.load_from_globals() reads.
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import cli, console
from ..modules.config_options import option_groups
from .add import _LOAD_OPTIONS, model_options, save_model_entry_from_options
from .serve import (
    _collect_startup_models,
    _configure_api_key,
    _preflight_startup_warnings,
    _set_startup_models,
    _warn_missing_models,
)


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
@click.option("--load-models", "--lm",
              required=False,
              help="Load additional saved models on startup, alongside the model this command adds. Specify once followed by space-separated model names.")
@click.option("--use-api-key", is_flag=True, default=False,
              help="Require OPENARC_API_KEY for all requests.")
@click.option("-v", "--verbose", count=True, default=0,
              help="Increase verbosity: -v warnings, -vv info + HTTP requests, -vvv debug, -vvvv debug incl. third-party libraries.")
@click.argument('startup_models', nargs=-1, required=False)
@model_options
@click.pass_context
def run(ctx, host, port, load_models, use_api_key, verbose, startup_models,
        model_path, model_name, engine, model_type, device,
        runtime_config, cache_dir, draft_model_path, draft_device,
        num_assistant_tokens, assistant_confidence_threshold,
        tool_call_parser, context_window, **config_values):
    """- Add a model to the config file, then start the server with it loaded.

    \b
    Combines `openarc add` and `openarc serve start`: the model entry is
    written to config.yaml exactly as `openarc add` would write it, then the
    server starts and loads the model (plus any extra models passed via
    --load-models or as positional arguments).

    \b
    Example:
        openarc run --host 0.0.0.0 --port 8000 --model-name test \
            --model-path /path/to/model/ --device GPU --engine ovgenai --model-type vlm
    """
    from ..modules.launch_server import start_server

    console.print(f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    # 1. Add the model: same validation, entry building and persistence as
    #    `openarc add` (exits via ctx.exit(1) on any validation failure).
    save_model_entry_from_options(
        ctx,
        model_name=model_name,
        model_path=model_path,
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

    # 2. The model just added is always loaded at startup; extra saved models
    #    can ride along via --load-models / positional arguments.
    models_to_load = [model_name] + _collect_startup_models(load_models, startup_models)

    missing = _warn_missing_models(ctx.obj.server_config, models_to_load)
    _set_startup_models(models_to_load)
    _preflight_startup_warnings(ctx.obj.server_config, models_to_load, missing)

    # 3. Authentication, then hand over to the server (this call blocks).
    _configure_api_key(use_api_key)

    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")
    start_server(host=host, port=port, verbose=verbose)


# Help panels for `openarc run`: the server flags first, then the same
# per-config.yaml-key panels `openarc add` shows.
RICH_CLICK_OPTION_GROUPS["*run"] = [
    {
        "name": "server",
        "options": ["help", "host", "port", "load_models", "use_api_key", "verbose"],
    },
    *option_groups(_LOAD_OPTIONS),
]