"""
Add command - Add a model configuration to the config file.
"""
import click

# rich_click's package namespace falls through to click for unknown names, so
# the globals module is imported directly. Mutating its dict in place is what
# RichHelpConfiguration.load_from_globals() reads.
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import cli, console
from ..modules.config_options import option_groups
from ..modules.load_options import LOAD_OPTION_NAMES, build_model_entry, load_options


@cli.command()
@load_options
@click.pass_context
def add(ctx, model_path, model_name, engine, model_type, device, runtime_config, cache_dir, draft_model_path, draft_device, num_assistant_tokens, assistant_confidence_threshold, tool_call_parser, context_window, **config_values):
    """- Add a model configuration to the config file.

    \b
    Model defaults (--temperature, --max-tokens, --max-num-seqs, --guidance-scale,
    --num-inference-steps, ...) are
    generated from the pydantic contracts in src/server/schemas/modeling, so
    they never drift from the request schema. Each help panel below is one
    config.yaml key. A flag is written to the key that backs it for the chosen
    --model-type, and a flag that does not apply to that model type is
    rejected. Only flags you actually pass are written, so everything else
    keeps using the contract's own default.
    """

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

    ctx.obj.server_config.save_model_entry(model_name, entry)
    console.print(f"[green]Model configuration saved:[/green] {model_name}")
    console.print(f"[dim]Use 'openarc load {model_name}' to load this model.[/dim]")


# One help panel per config.yaml key, keyed by the command path rich_click
# matches against. This mutates rich_click's own groups, so there is no custom
# panel code to maintain. The option declarations live in load_options.py so
# `openarc run` shows the identical panels.
RICH_CLICK_OPTION_GROUPS["*add"] = option_groups(["help", *LOAD_OPTION_NAMES])
