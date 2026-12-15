"""
Plug any model into the streaming loop.

Every adapter returns a ``CompleteFn``: ``async (system, user_text, image_png) -> text``.
Pick one with a spec string, e.g. on the command line ``--model openai:gpt-5``:

    anthropic:<model>      Claude via the Anthropic API         ANTHROPIC_API_KEY
    openai:<model>         GPT via the OpenAI API               OPENAI_API_KEY
    gemini:<model>         Gemini (OpenAI-compatible endpoint)  GEMINI_API_KEY
    ollama:<model>         local model through Ollama           (no key)
    compat:<model>         any OpenAI-compatible server         OPENAI_BASE_URL, OPENAI_API_KEY
                           (OpenRouter, Groq, Together, vLLM, LM Studio, ...)
    cmd:<shell command>    any CLI that reads the prompt on stdin and prints a reply,
                           e.g.  cmd:claude -p   (Claude Code, headless; text only)

Vision models get the screen as a PNG. Text-only ones (``cmd:``) get a text
description of the frame, which is far weaker for clicking on things.
"""
from __future__ import annotations

import asyncio
import base64
import os
import shlex
from typing import Any, Dict, List, Optional

from .policy import CompleteFn

DEFAULT_TIMEOUT = 60.0


def _client(transport: Any = None, timeout: float = DEFAULT_TIMEOUT):
    import httpx
    return httpx.AsyncClient(timeout=timeout, transport=transport)


def anthropic_complete(model: str, api_key: Optional[str] = None, max_tokens: int = 1024,
                       base_url: str = "https://api.anthropic.com",
                       transport: Any = None) -> CompleteFn:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        content: List[Dict[str, Any]] = []
        if image:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.b64encode(image).decode()}})
        content.append({"type": "text", "text": user})
        async with _client(transport) as c:
            r = await c.post(f"{base_url}/v1/messages", headers={
                "x-api-key": key, "anthropic-version": "2023-06-01",
                "content-type": "application/json"}, json={
                "model": model, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": content}]})
            r.raise_for_status()
            data = r.json()
        return "".join(b.get("text", "") for b in data.get("content", []))
    return _complete


def openai_compatible_complete(model: str, base_url: str = "https://api.openai.com/v1",
                               api_key: Optional[str] = None, max_tokens: int = 1024,
                               transport: Any = None,
                               token_field: str = "max_tokens") -> CompleteFn:
    """Chat Completions API: OpenAI and the many servers that copy it."""
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    base_url = base_url.rstrip("/")

    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        if image:
            content: Any = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(image).decode()}},
            ]
        else:
            content = user
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"
        async with _client(transport) as c:
            r = await c.post(f"{base_url}/chat/completions", headers=headers, json={
                "model": model, token_field: max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": content}]})
            r.raise_for_status()
            data = r.json()
        return data["choices"][0]["message"].get("content") or ""
    return _complete


def command_complete(command: str, timeout: float = 120.0) -> CompleteFn:
    """Run a CLI per decision: system + prompt on stdin, reply on stdout.

    Works with Claude Code (``claude -p``) or any local script. It cannot see
    the screen image, only the text description of the frame.
    """
    argv = shlex.split(command)

    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        prompt = f"{system}\n\n{user}\n"
        try:
            out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError(f"model command timed out after {timeout}s")
        if proc.returncode != 0:
            raise RuntimeError(f"model command failed: {err.decode(errors='replace')[:300]}")
        return out.decode(errors="replace")
    return _complete


def make_complete(spec: str, transport: Any = None) -> CompleteFn:
    """Build a ``CompleteFn`` from ``provider:model``. See module docstring."""
    provider, _, rest = spec.partition(":")
    provider = provider.lower().strip()
    if not rest:
        raise ValueError(f"model spec must look like provider:model, got {spec!r}")
    if provider in ("anthropic", "claude"):
        return anthropic_complete(rest, transport=transport)
    if provider in ("openai", "gpt"):
        return openai_compatible_complete(rest, transport=transport,
                                          token_field="max_completion_tokens")
    if provider == "gemini":
        return openai_compatible_complete(
            rest, base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", ""),
            transport=transport)
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        return openai_compatible_complete(rest, base_url=f"{host}/v1", api_key="",
                                          transport=transport)
    if provider in ("compat", "openai-compatible"):
        base = os.environ.get("OPENAI_BASE_URL")
        if not base:
            raise ValueError("compat: needs OPENAI_BASE_URL (e.g. https://openrouter.ai/api/v1)")
        return openai_compatible_complete(rest, base_url=base, transport=transport)
    if provider in ("cmd", "command"):
        return command_complete(rest)
    raise ValueError(f"unknown model provider {provider!r}")


def is_vision(spec: str) -> bool:
    return spec.partition(":")[0].lower() not in ("cmd", "command")
