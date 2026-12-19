"""Unit tests for locallm."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from google.antigravity import Agent, BuiltinTools, hooks, policy, types
from typer.testing import CliRunner

from locallm import backends, cli
from locallm.runner import (
    StreamRenderer,
    TraceOptions,
    _compact_preview,
    _CompactionLogger,
    _stream_turn,
    build_agent_config,
)


def test_build_agent_config_defaults(tmp_path: Path) -> None:
    target = backends.BackendTarget(
        backend="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3:8b",
    )
    cfg = build_agent_config(target=target, workspace=tmp_path)

    assert cfg.model == "qwen3:8b"
    assert cfg.base_url == "http://127.0.0.1:11434/v1"
    assert cfg.compaction_config is not None
    assert cfg.compaction_config.token_threshold == 32768
    assert cfg.capabilities is not None
    assert cfg.capabilities.enable_subagents is False
    assert cfg.capabilities.tool_output_truncation_config is not None
    assert cfg.capabilities.tool_output_truncation_config.max_tokens == 4000
    tool_values = [t.value for t in (cfg.capabilities.enabled_tools or [])]
    assert tool_values == ["run_command", "view_file", "create_file", "edit_file"]
    assert cfg.policies is not None
    assert cfg.policies[0].tool == BuiltinTools.RUN_COMMAND.value
    assert cfg.policies[0].decision == policy.Decision.DENY


def test_build_agent_config_fs_search_and_allow_commands(tmp_path: Path) -> None:
    target = backends.BackendTarget(
        backend="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3:8b",
    )
    cfg = build_agent_config(
        target=target,
        workspace=tmp_path,
        compaction_tokens=4096,
        tool_output_max_tokens=2048,
        allow_commands=True,
        sandbox=True,
        fs_search=True,
    )

    assert cfg.compaction_config is not None
    assert cfg.compaction_config.token_threshold == 4096
    assert cfg.capabilities is not None
    tool_values = [t.value for t in (cfg.capabilities.enabled_tools or [])]
    assert "list_directory" in tool_values
    assert "search_directory" in tool_values
    assert "find_file" in tool_values
    assert cfg.capabilities.tool_output_truncation_config is not None
    assert cfg.capabilities.tool_output_truncation_config.max_tokens == 2048
    assert cfg.capabilities.run_command_config is not None
    assert cfg.capabilities.run_command_config.enable_sandbox is True


def test_build_agent_config_interactive_enables_ask_question_and_confirm(
    tmp_path: Path,
) -> None:
    target = backends.BackendTarget(
        backend="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3:8b",
    )
    cfg = build_agent_config(target=target, workspace=tmp_path, interactive=True)

    assert cfg.capabilities is not None
    tool_values = [t.value for t in (cfg.capabilities.enabled_tools or [])]
    assert BuiltinTools.ASK_QUESTION.value in tool_values
    assert cfg.policies is not None
    assert cfg.policies[0].tool == BuiltinTools.RUN_COMMAND.value
    assert cfg.policies[0].decision == policy.Decision.ASK_USER
    assert cfg.hooks is not None
    assert len(cfg.hooks) == 2


def test_default_ollama_root_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert backends._default_ollama_root() == "http://127.0.0.1:11434"

    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert backends._default_ollama_root() == "http://127.0.0.1:11434"

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:22434")
    assert backends._default_ollama_root() == "http://127.0.0.1:22434"

    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.example.com")
    assert backends._default_ollama_root() == "https://ollama.example.com:11434"


def test_read_lmstudio_http_config_handles_invalid_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / ".lmstudio" / ".internal" / "http-server-config.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(json.dumps({"networkInterface": "0.0.0.0", "port": "not-a-port"}))
    monkeypatch.setattr(backends.Path, "home", lambda: tmp_path)

    assert backends._read_lmstudio_http_config() == ("127.0.0.1", 1234)


def test_resolve_backend_openai_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends, "_detect_openai_model", lambda url: "local-gguf")
    target = backends.resolve_backend(
        backend="openai",
        base_url="http://127.0.0.1:8080/v1/",
        auto_start=False,
    )
    assert target.backend == "openai"
    assert target.base_url == "http://127.0.0.1:8080/v1"
    assert target.model == "local-gguf"


def test_resolve_backend_rejects_unsupported_kind() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        backends.resolve_backend(backend=cast(backends.BackendKind, "invalid"))


def test_resolve_backend_lmstudio_explicit_url_skips_auto_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backends, "_read_lmstudio_http_config", lambda: ("127.0.0.1", 1234))
    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    with pytest.raises(RuntimeError, match="auto-start is only supported"):
        backends.resolve_backend(
            backend="lmstudio",
            base_url="http://127.0.0.1:9999/v1",
            auto_start=True,
        )


def test_resolve_backend_lmstudio_timeout_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends, "_read_lmstudio_http_config", lambda: ("127.0.0.1", 1234))
    monkeypatch.setattr(backends, "_find_lms_binary", lambda: Path("/usr/local/bin/lms"))
    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    monkeypatch.setattr(backends, "_wait_until_reachable", lambda url, timeout_seconds=10.0: False)
    monkeypatch.setattr(
        backends.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=args[0], returncode=0),
    )

    with pytest.raises(RuntimeError, match="Timed out waiting for LM Studio server"):
        backends.resolve_backend(backend="lmstudio", auto_start=True)


def test_resolve_backend_ollama_remote_skips_auto_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    with pytest.raises(RuntimeError, match="only supported for local endpoints"):
        backends.resolve_backend(
            backend="ollama",
            base_url="http://192.168.1.50:11434/v1",
            auto_start=True,
        )


def test_resolve_backend_ollama_early_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    class ExitedProc:
        returncode = 1

        def poll(self) -> int:
            return 1

    monkeypatch.setattr(backends, "_default_ollama_root", lambda: "http://127.0.0.1:11434")
    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    monkeypatch.setattr(backends.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(backends.subprocess, "Popen", lambda *args, **kwargs: ExitedProc())

    with pytest.raises(RuntimeError, match="exited early with status 1"):
        backends.resolve_backend(backend="ollama", auto_start=True)


def test_wait_until_reachable_stops_on_process_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    class ExitedProc:
        def poll(self) -> int:
            return 2

    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    assert (
        backends._wait_until_reachable(
            "http://127.0.0.1:11434/api/tags",
            timeout_seconds=10.0,
            process=cast(subprocess.Popen[Any], ExitedProc()),
        )
        is False
    )


def test_detect_lmstudio_model_skips_missing_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_lms_json(lms_bin: Path, args: list[str]) -> list[dict[str, Any]]:
        if args[0] == "ps":
            return [{"type": "llm"}]
        return [{"type": "llm", "modelKey": "qwen3-8b-mlx"}]

    monkeypatch.setattr(backends, "_lms_json", fake_lms_json)
    assert backends._detect_lmstudio_model(Path("/usr/bin/lms"), "http://127.0.0.1:1234/v1") == (
        "qwen3-8b-mlx"
    )


def test_detect_ollama_model_skips_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "models": [
                    {"name": "nomic-embed-text:latest"},
                    {"name": "qwen3:8b"},
                ]
            }

    class FakeClient:
        def __init__(self, timeout: float = 3.0) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def get(self, url: str) -> FakeResp:
            return FakeResp()

    monkeypatch.setattr(backends.httpx, "Client", FakeClient)
    assert backends._detect_ollama_model("http://127.0.0.1:11434") == "qwen3:8b"


def test_inspect_backends_prefers_http_and_survives_lms_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backends, "_default_ollama_root", lambda: "http://127.0.0.1:11434")
    monkeypatch.setattr(backends, "_list_ollama_models_http", lambda url: ["qwen3:8b"])
    monkeypatch.setattr(
        backends,
        "_list_ollama_models_cli",
        lambda bin_path: pytest.fail("CLI fallback should not run when HTTP succeeds"),
    )
    monkeypatch.setattr(backends.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(backends, "_find_lms_binary", lambda: Path("/usr/local/bin/lms"))
    monkeypatch.setattr(backends, "_is_url_ok", lambda url: False)
    monkeypatch.setattr(
        backends.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(cmd="lms", timeout=15)
        ),
    )

    info = backends.inspect_backends()
    assert info["ollama"]["reachable"] is True
    assert info["ollama"]["models"] == ["qwen3:8b"]
    assert info["lmstudio"]["loadedModels"] == []
    assert info["lmstudio"]["availableLlms"] == []


def test_compact_preview_truncates() -> None:
    assert _compact_preview("hello   world\nagain", 50) == "hello world again"
    assert _compact_preview("abcdefghij", 4) == "abcd..."


def test_compaction_logger_returns_none() -> None:
    err = io.StringIO()
    logger = _CompactionLogger(err=err)
    result = asyncio.run(
        logger.run(
            context=cast(hooks.HookContext, object()),
            data=cast(types.Step, object()),
        )
    )
    assert result is None
    assert "[compaction]" in err.getvalue()


def test_stream_renderer_outputs_thoughts_tools_and_stats() -> None:
    out = io.StringIO()
    err = io.StringIO()
    renderer = StreamRenderer(trace=TraceOptions(), out=out, err=err)

    renderer.handle_chunk(types.Thought(step_index=0, text="checking files..."))
    renderer.handle_chunk(
        types.ToolCall(
            name="view_file",
            args={"path": "README.md"},
            id="tc-1",
            step_id="s-1",
        )
    )
    renderer.handle_chunk(
        types.ToolResult(
            name="view_file",
            id="tc-1",
            step_id="s-1",
            result="hello world",
        )
    )
    renderer.handle_chunk(types.Text(step_index=1, text="Done!"))
    final = renderer.finish(
        usage=types.UsageMetadata(
            prompt_token_count=120,
            thoughts_token_count=30,
            candidates_token_count=10,
            total_token_count=160,
        ),
        elapsed_seconds=1.25,
    )

    assert final == "Done!"
    assert out.getvalue() == "Done!\n"
    err_text = err.getvalue()
    assert "[thought] checking files..." in err_text
    assert '[tool:view_file] {"path": "README.md"}' in err_text
    assert "[result:view_file] hello world" in err_text
    assert "[stats 1.2s | prompt=120 | think=30 | out=10 | total=160]" in err_text


def test_stream_renderer_handles_errors_and_disabled_flags() -> None:
    out = io.StringIO()
    err = io.StringIO()
    renderer = StreamRenderer(
        trace=TraceOptions(show_thoughts=False, show_tools=True, show_usage=False),
        out=out,
        err=err,
    )
    renderer.handle_chunk(types.Thought(step_index=0, text="hidden"))
    renderer.handle_chunk(
        types.ToolResult(
            name="run_command",
            id="tc-2",
            step_id="s-2",
            error="permission denied",
        )
    )
    renderer.finish(usage=None, elapsed_seconds=0.5)

    err_text = err.getvalue()
    assert "hidden" not in err_text
    assert "[result:run_command ERROR] permission denied" in err_text
    assert "[stats" not in err_text


def test_stream_turn_closes_open_stream_on_exception() -> None:
    class FailingResponse:
        usage_metadata = None

        @property
        def chunks(self) -> AsyncIterator[types.StreamChunk]:
            async def _gen() -> AsyncIterator[types.StreamChunk]:
                yield types.Thought(step_index=0, text="thinking")
                raise RuntimeError("connection dropped")

            return _gen()

    class FakeAgent:
        async def chat(self, prompt: str) -> FailingResponse:
            return FailingResponse()

    out = io.StringIO()
    err = io.StringIO()
    with pytest.raises(RuntimeError, match="connection dropped"):
        asyncio.run(
            _stream_turn(
                agent=cast(Agent, FakeAgent()),
                prompt="hi",
                trace=TraceOptions(),
                out=out,
                err=err,
            )
        )

    assert err.getvalue() == "[thought] thinking\n"


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.startswith("locallm ")


def test_cli_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "inspect_backends", lambda: {"ollama": {"reachable": False}})
    runner = CliRunner()
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {"ollama": {"reachable": False}}


def test_cli_reports_backend_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_resolve(**kwargs: object) -> backends.BackendTarget:
        raise RuntimeError("No Ollama model found.")

    monkeypatch.setattr(cli, "resolve_backend", fail_resolve)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["-p", "hello", "-w", str(tmp_path)])
    assert result.exit_code == 1
    assert "[locallm] error: No Ollama model found." in result.stderr


def test_cli_notes_disabled_commands_in_noninteractive_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        cli,
        "resolve_backend",
        lambda **kwargs: backends.BackendTarget(
            backend="ollama",
            base_url="http://127.0.0.1:11434/v1",
            model="qwen3:8b",
        ),
    )
    monkeypatch.setattr(cli, "run_once", lambda **kwargs: "ok")
    runner = CliRunner()
    result = runner.invoke(cli.app, ["-p", "hello", "-w", str(tmp_path)])
    assert result.exit_code == 0
    assert "`run_command` is disabled in non-interactive mode" in result.stderr


def test_cli_validates_compaction_tokens_and_workspace(tmp_path: Path) -> None:
    runner = CliRunner()
    bad_tokens = runner.invoke(
        cli.app, ["-p", "hello", "-w", str(tmp_path), "--compaction-tokens", "0"]
    )
    assert bad_tokens.exit_code != 0

    missing_ws = runner.invoke(cli.app, ["-p", "hello", "-w", str(tmp_path / "does-not-exist")])
    assert missing_ws.exit_code != 0
