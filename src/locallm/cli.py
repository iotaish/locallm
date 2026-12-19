"""Typer CLI entry point for `locallm`."""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer

from locallm.backends import BackendKind, inspect_backends, resolve_backend
from locallm.runner import (
    DEFAULT_COMPACTION_TOKENS,
    DEFAULT_PREVIEW_CHARS,
    DEFAULT_TOOL_OUTPUT_MAX_TOKENS,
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


def _print_version(value: bool) -> None:
    if not value:
        return
    try:
        pkg_version = version("locallm")
    except PackageNotFoundError:
        pkg_version = "0.0.0"
    typer.echo(f"locallm {pkg_version}")
    raise typer.Exit()


@app.callback(invoke_without_command=True)
def chat(
    ctx: typer.Context,
    show_version: Annotated[
        bool | None,
        typer.Option(
            "-V",
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = None,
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
        typer.Option(
            "-w",
            "--workspace",
            exists=True,
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Workspace directory exposed to the agent.",
        ),
    ] = Path("."),
    compaction_tokens: Annotated[
        int,
        typer.Option(
            "--compaction-tokens",
            min=1,
            help="Auto-compaction threshold for context.",
        ),
    ] = DEFAULT_COMPACTION_TOKENS,
    tool_output_max_tokens: Annotated[
        int,
        typer.Option(
            "--tool-output-max-tokens",
            min=1,
            help="Maximum tokens retained per tool output.",
        ),
    ] = DEFAULT_TOOL_OUTPUT_MAX_TOKENS,
    preview_chars: Annotated[
        int,
        typer.Option(
            "--preview-chars",
            min=1,
            help="Maximum characters shown in tool trace previews.",
        ),
    ] = DEFAULT_PREVIEW_CHARS,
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
    del show_version
    if ctx.invoked_subcommand is not None:
        return

    interactive = prompt is None
    try:
        target = resolve_backend(
            backend=backend,
            model=model,
            base_url=base_url,
            auto_start=auto_start,
        )
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"[locallm] error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    config = build_agent_config(
        target=target,
        workspace=workspace,
        compaction_tokens=compaction_tokens,
        tool_output_max_tokens=tool_output_max_tokens,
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
        preview_chars=preview_chars,
    )

    typer.echo(
        f"[locallm] backend={target.backend} model={target.model} "
        f"url={target.base_url} workspace={workspace.resolve()} "
        f"compaction={compaction_tokens}",
        err=True,
    )
    if not interactive and not allow_commands:
        typer.echo(
            "[locallm] note: `run_command` is disabled in non-interactive mode "
            "(pass `--allow-commands` to enable).",
            err=True,
        )

    try:
        if prompt is not None:
            run_once(config=config, prompt=prompt, trace=trace)
        else:
            run_interactive(config=config, trace=trace)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"[locallm] error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def status() -> None:
    """Show available local endpoints and models."""
    try:
        payload = inspect_backends()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"[locallm] error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
