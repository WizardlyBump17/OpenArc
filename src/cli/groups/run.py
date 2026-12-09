"""
Run command - Start the server, register a model, and load it in one step.

`openarc run` is the composition of `openarc serve start`, `openarc add` and
`openarc load`: it saves the model entry to the config, starts the server,
waits for it to accept requests, then asks it to load the model. The server
keeps running in the foreground until interrupted.
"""
import threading
import time

import click
import requests

# rich_click's package namespace falls through to click for unknown names, so
# the globals module is imported directly. Mutating its dict in place is what
# RichHelpConfiguration.load_from_globals() reads.
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import OpenArcCLI, cli, console
from ..modules.launch_server import start_server
from .add import _LOAD_OPTIONS, add, build_model_entry, option_groups
from .load import load_models as load_models_via_api
from .serve import handle_api_key, handle_startup_models

# Every model flag `openarc run` shares with `openarc add`, copied from the
# add command's own click params so the two can never drift apart.
_ADD_PARAM_NAMES = {
    "model_name", "model_path", "engine", "model_type", "device",
    "runtime_config", "cache_dir", "draft_model_path", "draft_device",
    "num_assistant_tokens", "assistant_confidence_threshold",
    "tool_call_parser", "context_window",
}
# After @cli.command() the options live on the Command's .params list.
_ADD_PARAMS = [p for p in getattr(add, "params", [])
               if getattr(p, "name", None) in _ADD_PARAM_NAMES]


def _add_options(command):
    """Decorator attaching openarc add's model flags to another command.

    Same mechanism as config_options(): click reverses __click_params__ when it
    builds the Command, so params are appended in reverse to keep registry
    order. The Option instances themselves are reused; click never mutates
    params, so sharing them between commands is safe.
    """
    params = getattr(command, "__click_params__", None)
    if params is None:
        params = []
        command.__click_params__ = params
    params.extend(reversed(_ADD_PARAMS))
    return command


assert _ADD_PARAMS, "openarc add's model flags could not be located"


# How long `run` waits for the freshly started server to accept requests.
_READY_TIMEOUT_S = 60.0

# Flags that belong to the server, not to the model entry.
_SERVER_PARAM_NAMES = {
    "host", "port", "load_models", "use_api_key", "verbose",
    "ready_timeout", "startup_models",
}

def _model_kwargs(kwargs: dict) -> dict:
    """Strip the server-only flags so run can hand the rest to `add`."""
    return {k: v for k, v in kwargs.items() if k not in _SERVER_PARAM_NAMES}


def _config_values(kwargs: dict) -> dict:
    """Strip server and add's dedicated load_config flags, leaving only the
    contract-derived options resolve_config_values() accepts. The dedicated
    flags are passed to build_model_entry() explicitly instead."""
    return {k: v for k, v in kwargs.items()
            if k not in _SERVER_PARAM_NAMES | _ADD_PARAM_NAMES}


def _server_is_up(cli_instance: OpenArcCLI, probe_url: str) -> bool:
    """True once the server answers on probe_url (any status code, including
    401: that proves the process is up even when the API key is wrong)."""
    try:
        requests.get(probe_url, headers=cli_instance.get_headers(), timeout=1)
        return True
    except requests.exceptions.RequestException:
        return False


@cli.command()
@click.option("--host", type=str, default="0.0.0.0", show_default=True,
              help="- Host to bind the server to")
@click.option("--port", type=int, default=8000, show_default=True,
              help="- Port to bind the server to")
@click.option("--load-models", "--lm",
              required=False,
              help="Load models on startup. Specify once followed by space-separated model names.")
@click.option("--use-api-key", is_flag=True, default=False,
              help="Require OPENARC_API_KEY for all requests.")
@click.option("-v", "--verbose", count=True, default=0,
              help="Increase verbosity: -v warnings, -vv info + HTTP requests, -vvv debug, -vvvv debug incl. third-party libraries.")
@click.option("--ready-timeout", type=float, default=_READY_TIMEOUT_S, show_default=True,
              help="Seconds to wait for the server to become ready before giving up.")
@click.argument('startup_models', nargs=-1, required=False)
@_add_options
@click.pass_context
def run(ctx, host, port, load_models, use_api_key, verbose, ready_timeout, startup_models, **kwargs):
    """- Start the server, add the model configuration and load the model.

    Combines 'openarc serve start', 'openarc add' and 'openarc load': the model
    entry is saved to the config, the server is started, and the model is loaded
    once the server is ready. The server then keeps running until interrupted.

    \b
    Examples:
        openarc run --host 0.0.0.0 --port 8000 --model-name test --model-path /path/to/model/ --engine ovgenai --device GPU --model-type vlm
    """
    model_name = kwargs.get("model_name")

    # Fail fast on a bad path or config option, before any server is started.
    # Revalidated by the add invocation below.
    try:
        build_model_entry(model_name, kwargs["model_path"], kwargs["engine"],
                           kwargs["model_type"], kwargs["device"],
                           runtime_config=kwargs.get("runtime_config"),
                           cache_dir=kwargs.get("cache_dir"),
                           draft_model_path=kwargs.get("draft_model_path"),
                           draft_device=kwargs.get("draft_device"),
                           num_assistant_tokens=kwargs.get("num_assistant_tokens"),
                           assistant_confidence_threshold=kwargs.get(
                               "assistant_confidence_threshold"),
                           tool_call_parser=kwargs.get("tool_call_parser"),
                           context_window=kwargs.get("context_window"),
                           config_values=_config_values(kwargs))
    except click.UsageError as e:
        console.print(f"[red]{e.format_message()}[/red]")
        ctx.exit(1)

    console.print(
        f"[dim]Using configuration: {ctx.obj.server_config.config_file}[/dim]")

    # 1. Register the model (openarc add).
    ctx.invoke(add, **_model_kwargs(kwargs))

    # 2. Server flags (openarc serve start). OPENARC_STARTUP_MODELS and
    #    OPENARC_API_KEY_REQUIRED are read when the server module is imported,
    #    so they must be set before the server thread starts.
    handle_startup_models(ctx.obj.server_config, load_models, startup_models)

    try:
        handle_api_key(use_api_key)
    except SystemExit:
        ctx.exit(1)

    console.print(f"[green]Starting OpenArc server on {host}:{port}[/green]")

    # uvicorn.run() installs signal handlers only on the main thread, so the
    # server runs in a daemon thread while the main thread polls readiness and
    # then blocks keeping the process alive.
    server_error: list = []

    def _serve():
        try:
            start_server(host=host, port=port, verbose=verbose)
        except BaseException as exc:  # pragma: no cover - bind failure, crash
            server_error.append(exc)

    thread = threading.Thread(target=_serve, name="openarc-server", daemon=True)
    thread.start()

    # 3. Wait for the server to accept requests, then load the model.
    # 0.0.0.0 is a bind address; connect to loopback instead.
    if host in ("0.0.0.0", "::"):
        base_url = f"http://127.0.0.1:{port}"
    else:
        base_url = f"http://{host}:{port}"
    cli_instance = OpenArcCLI(base_url=base_url)

    console.print(f"[cyan]waiting for server at {base_url}[/cyan]")
    started = time.monotonic()
    ready = False
    while time.monotonic() - started < ready_timeout:
        if server_error:
            console.print(f"[red]Server failed to start: {server_error[0]}[/red]")
            ctx.exit(1)
        if _server_is_up(cli_instance, f"{base_url}/openarc/status"):
            ready = True
            break
        time.sleep(0.25)

    if not ready:
        console.print(
            f"[red]Server did not become ready within {ready_timeout:g}s.[/red]")
        ctx.exit(1)

    # 4. Load the model (openarc load), reusing its loading machinery.
    successful, failed = load_models_via_api(
        ctx.obj.server_config,
        cli_instance,
        (model_name,),
        exit_on_failure=False,
    )
    if failed:
        console.print(
            f"[red]Model '{model_name}' failed to load (see above); "
            "shutting the server down.[/red]")
        ctx.exit(1)

    # Keep the main thread (and therefore the process) alive until interrupted.
    console.print(
        f"[dim]Server running on {host}:{port}. Press Ctrl+C to stop.[/dim]")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down.[/yellow]")


# One help panel per config.yaml key, same layout as `openarc add`, plus the
# server flags on their own panel.
RICH_CLICK_OPTION_GROUPS["*run"] = [
    {"name": "server", "options": [
        "help", "host", "port", "load_models", "use_api_key", "verbose",
        "ready_timeout"]},
    *option_groups(_LOAD_OPTIONS),
]