"""Local inference backend discovery and lifecycle helpers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

BackendKind = Literal["ollama", "openai", "lmstudio"]


@dataclass(frozen=True)
class BackendTarget:
    """Resolved local OpenAI-compatible backend endpoint and model identifier."""

    backend: BackendKind
    base_url: str
    model: str


def _find_lms_binary() -> Path | None:
    env_bin = os.environ.get("LMS_BIN")
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("lms")
    if found:
        return Path(found)
    default = Path.home() / ".lmstudio" / "bin" / "lms"
    if default.is_file() and os.access(default, os.X_OK):
        return default
    return None


def _read_lmstudio_http_config() -> tuple[str, int]:
    cfg_path = Path.home() / ".lmstudio" / ".internal" / "http-server-config.json"
    if not cfg_path.is_file():
        return "127.0.0.1", 1234
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "127.0.0.1", 1234
    host = str(data.get("networkInterface") or "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = int(data.get("port") or 1234)
    return host, port


def _lms_json(lms_bin: Path, args: list[str]) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [str(lms_bin), *args],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _is_url_ok(url: str) -> bool:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(url)
            return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _wait_until_reachable(url: str, timeout_seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _is_url_ok(url):
            return True
        time.sleep(0.4)
    return False


def _detect_openai_model(base_url: str) -> str:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url}/models")
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                if models and isinstance(models[0], dict) and models[0].get("id"):
                    return str(models[0]["id"])
    except (httpx.HTTPError, ValueError):
        pass
    raise RuntimeError(f"No models reported by {base_url}/models; pass `--model` explicitly.")


def _detect_lmstudio_model(lms_bin: Path | None, base_url: str) -> str:
    if lms_bin is not None:
        loaded = _lms_json(lms_bin, ["ps", "--json"])
        for item in loaded:
            if item.get("type") == "llm":
                return str(item.get("identifier") or item.get("modelKey"))
        if loaded:
            return str(loaded[0].get("identifier") or loaded[0].get("modelKey"))

        available = _lms_json(lms_bin, ["ls", "--json"])
        for item in available:
            if item.get("type") == "llm" and item.get("modelKey"):
                return str(item["modelKey"])

    return _detect_openai_model(base_url)


def _detect_ollama_model(ollama_url: str) -> str:
    def _pick_llm(names: list[str]) -> str | None:
        non_embed = [n for n in names if "embed" not in n.lower()]
        if non_embed:
            return non_embed[0]
        return names[0] if names else None

    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{ollama_url}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                names = [str(m["name"]) for m in models if isinstance(m, dict) and m.get("name")]
                picked = _pick_llm(names)
                if picked:
                    return picked
    except (httpx.HTTPError, ValueError):
        pass

    ollama_bin = shutil.which("ollama")
    if ollama_bin:
        proc = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, timeout=10.0)
        if proc.returncode == 0:
            names = [ln.split()[0] for ln in proc.stdout.splitlines()[1:] if ln.strip()]
            picked = _pick_llm(names)
            if picked:
                return picked

    raise RuntimeError(
        "No Ollama model found. Pull a model (e.g. `ollama pull qwen3:8b`) or pass `--model`."
    )


def resolve_backend(
    backend: BackendKind = "ollama",
    model: str | None = None,
    base_url: str | None = None,
    auto_start: bool = True,
) -> BackendTarget:
    """Resolve and optionally start the requested local inference backend."""
    if backend == "openai":
        resolved_base = (base_url or "http://127.0.0.1:8080/v1").rstrip("/")
        resolved_model = model or _detect_openai_model(resolved_base)
        return BackendTarget(backend="openai", base_url=resolved_base, model=resolved_model)

    if backend == "lmstudio":
        host, port = _read_lmstudio_http_config()
        resolved_base = (base_url or f"http://{host}:{port}/v1").rstrip("/")
        lms_bin = _find_lms_binary()
        if auto_start and not _is_url_ok(f"{resolved_base}/models"):
            if lms_bin is None:
                raise RuntimeError(
                    f"LM Studio server is not reachable at {resolved_base} and `lms` was not found."
                )
            subprocess.run(
                [str(lms_bin), "server", "start", "--port", str(port)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            _wait_until_reachable(f"{resolved_base}/models", timeout_seconds=10.0)

        resolved_model = model or _detect_lmstudio_model(lms_bin, resolved_base)
        return BackendTarget(backend="lmstudio", base_url=resolved_base, model=resolved_model)

    resolved_base = (base_url or "http://127.0.0.1:11434/v1").rstrip("/")
    ollama_root = resolved_base[:-3] if resolved_base.endswith("/v1") else resolved_base
    if auto_start and not _is_url_ok(f"{ollama_root}/api/tags"):
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise RuntimeError(
                f"Ollama server is not reachable at {ollama_root} and `ollama` was not found."
            )
        env = {
            **os.environ,
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
        }
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        if not _wait_until_reachable(f"{ollama_root}/api/tags", timeout_seconds=15.0):
            raise RuntimeError(f"Timed out waiting for `ollama serve` at {ollama_root}.")

    resolved_model = model or _detect_ollama_model(ollama_root)
    return BackendTarget(backend="ollama", base_url=resolved_base, model=resolved_model)


def inspect_backends() -> dict[str, Any]:
    """Return non-mutating status of configured local backends."""
    ollama_bin = shutil.which("ollama")
    ollama_reachable = _is_url_ok("http://127.0.0.1:11434/api/tags")
    ollama_models: list[str] = []
    if ollama_bin:
        proc = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, timeout=10.0)
        if proc.returncode == 0:
            ollama_models = [ln.split()[0] for ln in proc.stdout.splitlines()[1:] if ln.strip()]

    status: dict[str, Any] = {
        "ollama": {
            "ollamaBin": ollama_bin,
            "baseUrl": "http://127.0.0.1:11434/v1",
            "reachable": ollama_reachable,
            "models": ollama_models,
        }
    }

    lms_bin = _find_lms_binary()
    if lms_bin is not None:
        host, port = _read_lmstudio_http_config()
        lms_base = f"http://{host}:{port}/v1"
        lms_loaded = _lms_json(lms_bin, ["ps", "--json"])
        lms_models = _lms_json(lms_bin, ["ls", "--json"])
        status["lmstudio"] = {
            "lmsBin": str(lms_bin),
            "baseUrl": lms_base,
            "reachable": _is_url_ok(f"{lms_base}/models"),
            "loadedModels": [item.get("identifier") or item.get("modelKey") for item in lms_loaded],
            "availableLlms": [
                item.get("modelKey") for item in lms_models if item.get("type") == "llm"
            ],
        }

    return status
