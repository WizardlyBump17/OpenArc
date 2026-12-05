"""Shared server-startup handling for ``openarc serve start`` and ``openarc run``."""
import os


def configure_api_key(use_api_key: bool) -> None:
    """Set the API-key environment variables and report what clients must do.

    Exits with 1 if a key was requested but OPENARC_API_KEY is not set.
    """
    from ..main import console

    if use_api_key:
        if not os.getenv("OPENARC_API_KEY"):
            console.print("[red]Error: You chose to require an API key but OPENARC_API_KEY has not been set.[/red]")
            raise SystemExit(1)
        os.environ["OPENARC_API_KEY_REQUIRED"] = "true"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][green]True[/green] [dim][Clients connecting to the server must authenticate with OPENARC_API_KEY][/dim]")
    else:
        os.environ["OPENARC_API_KEY_REQUIRED"] = "false"
        console.print("[blue]OPENARC_API_KEY_REQUIRED=[/blue][yellow]False[/yellow] [dim][Clients do not need to authenticate.][/dim]")
