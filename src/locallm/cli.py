"""Typer CLI entry point for `locallm`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from locallm.backends import BackendKind, inspect_backends, resolve_backend
from locallm.runner import (
    DEFAULT_COMPACTION_TOKENS,
    TraceOptions,
    build_agent_config,
    run_interactive,
    run_once,
)

app = typer.Typer(
    name="locallm",
    help="Lightweight local LLM agent CLI tuned for resource-constrained machines.",
    no_args_is_help=False,
)


@app.callback(invoke_without_command=True)
def chat(
    ctx: typer.Context,
    prompt: Annotated[
        str | None,
        typer.Option("-p", "--prompt", help="Run a single prompt non-interactively."),
    ] = None,
    backend: Annotated[
        BackendKind,
        typer.Option("-b", "--backend", help="Local backend (`ollama`, `openai`, or `lmstudio`)."),
    ] = "ollama",
    model: Annotated[
        str | None,
        typer.Option("-m", "--model", help="Model ID (auto-detected when omitted)."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Override OpenAI-compatible `/v1` endpoint URL."),
    ] = None,
    workspace: Annotated[
        Path,
        typer.Option("-w", "--workspace", help="Workspace directory exposed to the agent."),
    ] = Path("."),
    compaction_tokens: Annotated[
        int,
        typer.Option("--compaction-tokens", help="Auto-compaction threshold for context."),
    ] = DEFAULT_COMPACTION_TOKENS,
    allow_commands: Annotated[
        bool,
        typer.Option("--allow-commands", help="Allow `run_command` without confirmation."),
    ] = False,
    sandbox: Annotated[
        bool,
        typer.Option("--sandbox", help="Enable OS-level sandbox on `run_command`."),
    ] = False,
    fs_search: Annotated[
        bool,
        typer.Option("--fs-search", help="Include list/search/find directory tools."),
    ] = False,
    show_thoughts: Annotated[
        bool,
        typer.Option(
            "--show-thoughts/--no-thoughts",
            help="Show streamed reasoning thoughts.",
        ),
    ] = True,
    show_tools: Annotated[
        bool,
        typer.Option(
            "--show-tools/--no-tools",
            help="Show tool calls and result previews.",
        ),
    ] = True,
    show_usage: Annotated[
        bool,
        typer.Option(
            "--show-usage/--no-usage",
            help="Show per-turn token counts and elapsed time.",
        ),
    ] = True,
    system_prompt: Annotated[
        str | None,
        typer.Option("-s", "--system-prompt", help="Optional custom system instructions."),
    ] = None,
    auto_start: Annotated[
        bool,
        typer.Option("--auto-start/--no-auto-start", help="Auto-start local server if stopped."),
    ] = True,
) -> None:
    """Start an interactive session or execute a single prompt with `-p`."""
    if ctx.invoked_subcommand is not None:
        return

    interactive = prompt is None
    target = resolve_backend(
        backend=backend,
        model=model,
        base_url=base_url,
        auto_start=auto_start,
    )
    config = build_agent_config(
        target=target,
        workspace=workspace,
        compaction_tokens=compaction_tokens,
        allow_commands=allow_commands,
        sandbox=sandbox,
        fs_search=fs_search,
        system_instructions=system_prompt,
        interactive=interactive,
    )
    trace = TraceOptions(
        show_thoughts=show_thoughts,
        show_tools=show_tools,
        show_usage=show_usage,
    )

    typer.echo(
        f"[locallm] backend={target.backend} model={target.model} "
        f"url={target.base_url} workspace={workspace.resolve()} "
        f"compaction={compaction_tokens}",
        err=True,
    )

    if prompt is not None:
        run_once(config=config, prompt=prompt, trace=trace)
    else:
        run_interactive(config=config, trace=trace)


@app.command()
def status() -> None:
    """Show available local endpoints and models."""
    typer.echo(json.dumps(inspect_backends(), indent=2, ensure_ascii=False))
