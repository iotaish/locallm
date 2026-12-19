"""Agent configuration, streaming trace renderer, and execution runners."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from google.antigravity import (
    Agent,
    AgentBehavior,
    BuiltinTools,
    CapabilitiesConfig,
    CompactionConfig,
    LocalOpenAIAgentConfig,
    hooks,
    policy,
    types,
)
from google.antigravity.utils.interactive import (
    AskQuestionHook,
    ask_user_handler,
    async_input,
)

from locallm.backends import BackendTarget

DEFAULT_COMPACTION_TOKENS = 32768
DEFAULT_TOOL_OUTPUT_MAX_TOKENS = 4000

_DIM = "\033[2m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_RESET = "\033[0m"


class TraceOptions:
    """Display options for streaming inference internals."""

    def __init__(
        self,
        show_thoughts: bool = True,
        show_tools: bool = True,
        show_usage: bool = True,
        preview_chars: int = 240,
    ) -> None:
        self.show_thoughts = show_thoughts
        self.show_tools = show_tools
        self.show_usage = show_usage
        self.preview_chars = preview_chars


class _CompactionLogger(hooks.OnCompactionHook):
    async def run(self, context: hooks.HookContext, data: Any) -> Any:
        sys.stderr.write("\n[compaction] older turns summarized to stay within context limit\n")
        sys.stderr.flush()
        return data


def _compact_preview(value: Any, limit: int) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except TypeError:
            text = repr(value)
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return f"{single[:limit]}..."


def _upgrade_interactive_policies(
    policies: Sequence[policy.Policy],
) -> list[policy.Policy]:
    upgraded: list[policy.Policy] = []
    for item in policies:
        if (
            item.tool == BuiltinTools.RUN_COMMAND.value
            and item.decision == policy.Decision.DENY
            and item.when is None
        ):
            upgraded.append(
                policy.ask_user(
                    BuiltinTools.RUN_COMMAND.value,
                    handler=ask_user_handler,
                    name=item.name or "interactive_confirm",
                )
            )
        else:
            upgraded.append(item)
    return upgraded


def build_agent_config(
    target: BackendTarget,
    workspace: Path,
    compaction_tokens: int = DEFAULT_COMPACTION_TOKENS,
    tool_output_max_tokens: int = DEFAULT_TOOL_OUTPUT_MAX_TOKENS,
    allow_commands: bool = False,
    sandbox: bool = False,
    fs_search: bool = False,
    system_instructions: str | None = None,
    interactive: bool = False,
) -> LocalOpenAIAgentConfig:
    """Create a 16GB-friendly `LocalOpenAIAgentConfig` with `.lightweight()` applied."""
    tools = list(BuiltinTools.minimal())
    if fs_search:
        tools.extend(
            [
                BuiltinTools.LIST_DIR,
                BuiltinTools.SEARCH_DIR,
                BuiltinTools.FIND_FILE,
            ]
        )

    policies: list[policy.Policy] = (
        [policy.allow_all()] if allow_commands else list(policy.confirm_run_command())
    )
    if interactive:
        policies = _upgrade_interactive_policies(policies)

    capabilities = CapabilitiesConfig(
        enabled_tools=tools,
        agent_behavior=AgentBehavior.INTERACTIVE if interactive else AgentBehavior.MINIMAL,
        run_command_config=types.RunCommandConfig(enable_sandbox=sandbox),
        tool_output_truncation_config=types.ToolOutputTruncationConfig(
            max_tokens=tool_output_max_tokens,
        ),
    )

    hook_list: list[Any] = [_CompactionLogger()]
    if interactive:
        hook_list.append(AskQuestionHook())

    cfg = LocalOpenAIAgentConfig(
        model=target.model,
        base_url=target.base_url,
        workspaces=[str(workspace.resolve())],
        compaction_config=CompactionConfig(token_threshold=compaction_tokens),
        capabilities=capabilities,
        policies=policies,
        hooks=hook_list,
        system_instructions=system_instructions,
    )
    return cfg.lightweight()


class StreamRenderer:
    """Renders thoughts, tool calls/results, answer text, and token usage."""

    def __init__(
        self,
        trace: TraceOptions,
        out: TextIO | None = None,
        err: TextIO | None = None,
    ) -> None:
        self.trace = trace
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self._is_tty = bool(getattr(self.err, "isatty", lambda: False)())
        self._in_thought = False
        self._in_text = False
        self._text_parts: list[str] = []

    def _style(self, color: str, text: str) -> str:
        return f"{color}{text}{_RESET}" if self._is_tty else text

    def _close_thought(self) -> None:
        if self._in_thought:
            self.err.write("\n")
            self.err.flush()
            self._in_thought = False

    def _close_text(self) -> None:
        if self._in_text:
            self.out.write("\n")
            self.out.flush()
            self._in_text = False

    def handle_chunk(self, chunk: types.StreamChunk | types.ToolCall | types.ToolResult) -> None:
        """Process a single semantic chunk from `ChatResponse.chunks`."""
        if isinstance(chunk, types.Thought):
            if not self.trace.show_thoughts or not chunk.text:
                return
            self._close_text()
            if not self._in_thought:
                self.err.write(self._style(_DIM + _CYAN, "[thought] "))
                self._in_thought = True
            self.err.write(self._style(_DIM, chunk.text))
            self.err.flush()
            return

        if isinstance(chunk, types.ToolCall):
            if not self.trace.show_tools:
                return
            self._close_thought()
            self._close_text()
            args_str = _compact_preview(chunk.args, self.trace.preview_chars)
            self.err.write(self._style(_YELLOW, f"[tool:{chunk.name}] {args_str}\n"))
            self.err.flush()
            return

        if isinstance(chunk, types.ToolResult):
            if not self.trace.show_tools:
                return
            self._close_thought()
            self._close_text()
            if chunk.error or chunk.exception:
                detail = _compact_preview(chunk.error or chunk.exception, self.trace.preview_chars)
                self.err.write(self._style(_RED, f"[result:{chunk.name} ERROR] {detail}\n"))
            else:
                detail = _compact_preview(chunk.result, self.trace.preview_chars)
                self.err.write(self._style(_DIM, f"[result:{chunk.name}] {detail}\n"))
            self.err.flush()
            return

        if isinstance(chunk, types.Text) and chunk.text:
            self._close_thought()
            self._in_text = True
            self.out.write(chunk.text)
            self.out.flush()
            self._text_parts.append(chunk.text)

    def finish(self, usage: types.UsageMetadata | None, elapsed_seconds: float) -> str:
        """Finalize stream output and optionally print token/timing stats."""
        self._close_thought()
        self._close_text()
        if self.trace.show_usage:
            parts = [f"{elapsed_seconds:.1f}s"]
            if usage is not None:
                if usage.prompt_token_count is not None:
                    parts.append(f"prompt={usage.prompt_token_count}")
                if usage.thoughts_token_count:
                    parts.append(f"think={usage.thoughts_token_count}")
                if usage.candidates_token_count is not None:
                    parts.append(f"out={usage.candidates_token_count}")
                if usage.total_token_count is not None:
                    parts.append(f"total={usage.total_token_count}")
            self.err.write(self._style(_DIM, f"[stats {' | '.join(parts)}]\n"))
            self.err.flush()
        return "".join(self._text_parts)


async def _stream_turn(
    agent: Agent,
    prompt: str,
    trace: TraceOptions,
) -> str:
    renderer = StreamRenderer(trace=trace)
    started = time.monotonic()
    response = await agent.chat(prompt)
    async for chunk in response.chunks:
        renderer.handle_chunk(chunk)
    elapsed = time.monotonic() - started
    return renderer.finish(usage=response.usage_metadata, elapsed_seconds=elapsed)


async def _run_once_async(
    config: LocalOpenAIAgentConfig,
    prompt: str,
    trace: TraceOptions,
) -> str:
    async with Agent(config=config) as agent:
        return await _stream_turn(agent=agent, prompt=prompt, trace=trace)


def run_once(
    config: LocalOpenAIAgentConfig,
    prompt: str,
    trace: TraceOptions | None = None,
) -> str:
    """Run a single prompt synchronously and stream reasoning, tools, and output."""
    return asyncio.run(
        _run_once_async(
            config=config,
            prompt=prompt,
            trace=trace or TraceOptions(),
        )
    )


async def _run_interactive_async(
    config: LocalOpenAIAgentConfig,
    trace: TraceOptions,
) -> None:
    print("Starting locallm interactive loop. Type 'exit' or 'quit' to end.")
    async with Agent(config=config) as agent:
        while True:
            try:
                user_input = (await async_input("\nUser: ")).strip()
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit"}:
                    print("Goodbye!")
                    break
                await _stream_turn(agent=agent, prompt=user_input, trace=trace)
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break


def run_interactive(
    config: LocalOpenAIAgentConfig,
    trace: TraceOptions | None = None,
) -> None:
    """Start the interactive terminal loop with live thoughts and tool tracing."""
    asyncio.run(_run_interactive_async(config=config, trace=trace or TraceOptions()))
