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
from urllib.parse import urlparse

import httpx

BackendKind = Literal["ollama", "openai", "lmstudio"]

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"}


@dataclass(frozen=True)
class BackendTarget:
    """Resolved local OpenAI-compatible backend endpoint and model identifier."""

    backend: BackendKind
    base_url: str
    model: str


def _default_ollama_root() -> str:
    raw = os.environ.get("OLLAMA_HOST", "").strip()
    if not raw:
        return "http://127.0.0.1:11434"
    normalized = raw if "://" in raw else f"http://{raw}"
    parsed = urlparse(normalized)
    host = parsed.hostname or "127.0.0.1"
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    port = parsed.port or 11434
    scheme = parsed.scheme or "http"
    host_fmt = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host_fmt}:{port}"


def _parse_local_ollama_host(ollama_root: str) -> str | None:
    parsed = urlparse(ollama_root)
    host = parsed.hostname
    if not host or host not in _LOCAL_HOSTS:
        return None
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    port = parsed.port or 11434
    host_fmt = f"[{host}]" if ":" in host else host
    return f"{host_fmt}:{port}"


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
        if not isinstance(data, dict):
            return "127.0.0.1", 1234
        host = str(data.get("networkInterface") or "127.0.0.1")
        if host == "0.0.0.0":
            host = "127.0.0.1"
        port = int(data.get("port") or 1234)
        return host, port
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return "127.0.0.1", 1234


def _lms_json(lms_bin: Path, args: list[str]) -> list[dict[str, Any]]:
    try:
        proc = subprocess.run(
            [str(lms_bin), *args],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def _extract_lmstudio_model_id(item: dict[str, Any]) -> str | None:
    raw = item.get("identifier") or item.get("modelKey")
    return str(raw) if raw else None


def _is_url_ok(url: str) -> bool:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(url)
            return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _wait_until_reachable(
    url: str,
    timeout_seconds: float = 15.0,
    process: subprocess.Popen[Any] | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _is_url_ok(url):
            return True
        if process is not None and process.poll() is not None:
            return False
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
                model_id = _extract_lmstudio_model_id(item)
                if model_id:
                    return model_id
        for item in loaded:
            model_id = _extract_lmstudio_model_id(item)
            if model_id:
                return model_id

        available = _lms_json(lms_bin, ["ls", "--json"])
        for item in available:
            if item.get("type") == "llm" and item.get("modelKey"):
                return str(item["modelKey"])

    return _detect_openai_model(base_url)


def _list_ollama_models_http(ollama_url: str) -> list[str] | None:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{ollama_url}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                return [str(m["name"]) for m in models if isinstance(m, dict) and m.get("name")]
    except (httpx.HTTPError, ValueError):
        return None
    return None


def _list_ollama_models_cli(ollama_bin: str) -> list[str]:
    try:
        proc = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [ln.split()[0] for ln in proc.stdout.splitlines()[1:] if ln.strip()]


def _detect_ollama_model(ollama_url: str) -> str:
    def _pick_llm(names: list[str]) -> str | None:
        non_embed = [n for n in names if "embed" not in n.lower()]
        if non_embed:
            return non_embed[0]
        return names[0] if names else None

    http_names = _list_ollama_models_http(ollama_url)
    if http_names:
        picked = _pick_llm(http_names)
        if picked:
            return picked

    ollama_bin = shutil.which("ollama")
    if ollama_bin:
        picked = _pick_llm(_list_ollama_models_cli(ollama_bin))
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
        default_base = f"http://{host}:{port}/v1"
        resolved_base = (base_url or default_base).rstrip("/")
        lms_bin = _find_lms_binary()
        if auto_start and not _is_url_ok(f"{resolved_base}/models"):
            if base_url is not None and resolved_base != default_base:
                raise RuntimeError(
                    f"LM Studio server is not reachable at {resolved_base} "
                    "(auto-start is only supported for the configured local endpoint)."
                )
            if lms_bin is None:
                raise RuntimeError(
                    f"LM Studio server is not reachable at {resolved_base} and `lms` was not found."
                )
            try:
                subprocess.run(
                    [str(lms_bin), "server", "start", "--port", str(port)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30.0,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"Failed to start LM Studio server: {exc}") from exc
            if not _wait_until_reachable(f"{resolved_base}/models", timeout_seconds=10.0):
                raise RuntimeError(f"Timed out waiting for LM Studio server at {resolved_base}.")

        resolved_model = model or _detect_lmstudio_model(lms_bin, resolved_base)
        return BackendTarget(backend="lmstudio", base_url=resolved_base, model=resolved_model)

    if backend == "ollama":
        resolved_base = (base_url or f"{_default_ollama_root()}/v1").rstrip("/")
        ollama_root = resolved_base.removesuffix("/v1")
        if auto_start and not _is_url_ok(f"{ollama_root}/api/tags"):
            local_host = _parse_local_ollama_host(ollama_root)
            if local_host is None:
                raise RuntimeError(
                    f"Ollama server is not reachable at {ollama_root} "
                    "(auto-start is only supported for local endpoints)."
                )
            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                raise RuntimeError(
                    f"Ollama server is not reachable at {ollama_root} and `ollama` was not found."
                )
            env = {
                **os.environ,
                "OLLAMA_HOST": local_host,
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
            }
            try:
                proc = subprocess.Popen(
                    [ollama_bin, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
            except OSError as exc:
                raise RuntimeError(f"Failed to launch `ollama serve`: {exc}") from exc
            if not _wait_until_reachable(
                f"{ollama_root}/api/tags", timeout_seconds=15.0, process=proc
            ):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"`ollama serve` exited early with status {proc.returncode} "
                        f"while starting at {ollama_root}."
                    )
                raise RuntimeError(f"Timed out waiting for `ollama serve` at {ollama_root}.")

        resolved_model = model or _detect_ollama_model(ollama_root)
        return BackendTarget(backend="ollama", base_url=resolved_base, model=resolved_model)

    raise ValueError(f"Unsupported backend: {backend!r}")


def inspect_backends() -> dict[str, Any]:
    """Return non-mutating status of configured local backends."""
    ollama_bin = shutil.which("ollama")
    ollama_root = _default_ollama_root()
    http_models = _list_ollama_models_http(ollama_root)
    ollama_reachable = http_models is not None
    if http_models is not None:
        ollama_models = http_models
    elif ollama_bin:
        ollama_models = _list_ollama_models_cli(ollama_bin)
    else:
        ollama_models = []

    status: dict[str, Any] = {
        "ollama": {
            "ollamaBin": ollama_bin,
            "baseUrl": f"{ollama_root}/v1",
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
            "loadedModels": [
                model_id
                for item in lms_loaded
                if (model_id := _extract_lmstudio_model_id(item)) is not None
            ],
            "availableLlms": [
                str(item["modelKey"])
                for item in lms_models
                if item.get("type") == "llm" and item.get("modelKey")
            ],
        }

    return status
