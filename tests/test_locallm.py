"""Unit tests for locallm."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from google.antigravity import types

from locallm import backends
from locallm.runner import StreamRenderer, TraceOptions, build_agent_config


def test_build_agent_config_defaults(tmp_path: Path) -> None:
    target = backends.BackendTarget(
        backend="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="minicpm5-15b-a2.5b:latest",
    )
    cfg = build_agent_config(target=target, workspace=tmp_path)

    assert cfg.model == "minicpm5-15b-a2.5b:latest"
    assert cfg.base_url == "http://127.0.0.1:11434/v1"
    assert cfg.compaction_config is not None
    assert cfg.compaction_config.token_threshold == 32768
    assert cfg.capabilities is not None
    assert cfg.capabilities.enable_subagents is False
    assert cfg.capabilities.tool_output_truncation_config is not None
    assert cfg.capabilities.tool_output_truncation_config.max_tokens == 4000
    tool_values = [t.value for t in (cfg.capabilities.enabled_tools or [])]
    assert tool_values == ["run_command", "view_file", "create_file", "edit_file"]


def test_build_agent_config_fs_search_and_allow_commands(tmp_path: Path) -> None:
    target = backends.BackendTarget(
        backend="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="minicpm5-15b-a2.5b:latest",
    )
    cfg = build_agent_config(
        target=target,
        workspace=tmp_path,
        compaction_tokens=4096,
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
    assert cfg.capabilities.run_command_config is not None
    assert cfg.capabilities.run_command_config.enable_sandbox is True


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


def test_detect_ollama_model_skips_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "models": [
                    {"name": "nomic-embed-text:latest"},
                    {"name": "minicpm5-15b-a2.5b:latest"},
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
    assert backends._detect_ollama_model("http://127.0.0.1:11434/v1") == "minicpm5-15b-a2.5b:latest"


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
