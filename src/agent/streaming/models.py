"""
Plug any model into the streaming loop.

Pick one with a spec string, e.g. on the command line ``--model claude-code:haiku``:

    claude-code[:<model>]  Claude Code CLI, i.e. YOUR CLAUDE SUBSCRIPTION.  `claude` logged in
                           Sees the screen; one warm process, replies streamed.
    anthropic:<model>      Claude via the Anthropic API         ANTHROPIC_API_KEY
    openai:<model>         GPT via the OpenAI API               OPENAI_API_KEY
    gemini:<model>         Gemini (OpenAI-compatible endpoint)  GEMINI_API_KEY
    ollama:<model>         local model through Ollama           (no key)
    compat:<model>         any OpenAI-compatible server         OPENAI_BASE_URL, OPENAI_API_KEY
                           (OpenRouter, Groq, Together, vLLM, LM Studio, ...)
    cmd:<shell command>    any CLI that reads the prompt on stdin (text only, slow)

All but ``cmd:`` stream their reply, so the loop can run the first action
while the model is still writing the next. Images are sent as PNG or JPEG
(detected from the bytes); JPEG is much smaller and so faster to upload.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

from .policy import CompleteFn, ModelStreamingPolicy, StreamFn

DEFAULT_TIMEOUT = 60.0


EFFORTS = ("low", "medium", "high", "xhigh", "max")


class ModelAuthError(RuntimeError):
    """The model refused our credentials. Retrying will not help."""


_AUTH_RE = None


def is_auth_problem(text: str) -> bool:
    global _AUTH_RE
    if _AUTH_RE is None:
        import re
        _AUTH_RE = re.compile(
            r"\b40[13]\b|authenticat|oauth|invalid (?:x-)?api[ _-]?key|not logged in|"
            r"please (?:run )?/?login|unauthori[sz]ed|permission denied", re.I)
    return bool(_AUTH_RE.search(text or ""))


CLAUDE_CODE_LOGIN_HINT = (
    "Claude Code is not logged in (or its login expired). In another terminal run "
    "`claude`, type /login and finish signing in, then type your command here again.")


def _raise_http(r: Any, who: str) -> None:
    if r.status_code in (401, 403):
        raise ModelAuthError(f"{who} rejected the API key (HTTP {r.status_code}). "
                             "Check the key in your environment variables.")
    r.raise_for_status()


def image_mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _client(transport: Any = None, timeout: float = DEFAULT_TIMEOUT):
    import httpx
    return httpx.AsyncClient(timeout=timeout, transport=transport)


async def _sse_data(response) -> AsyncIterator[Dict[str, Any]]:
    """Yield the JSON payload of each ``data:`` line of a server-sent-events stream."""
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def _collect(stream: StreamFn) -> CompleteFn:
    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        return "".join([d async for d in stream(system, user, image)])
    return _complete


# ─────────────────────────────────────────────────────────────────────────────
# Anthropic Messages API
# ─────────────────────────────────────────────────────────────────────────────

def anthropic_stream(model: str, api_key: Optional[str] = None, max_tokens: int = 1024,
                     base_url: str = "https://api.anthropic.com",
                     transport: Any = None) -> StreamFn:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    async def _stream(system: str, user: str, image: Optional[bytes]) -> AsyncIterator[str]:
        content: List[Dict[str, Any]] = []
        if image:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": image_mime(image), "data": _b64(image)}})
        content.append({"type": "text", "text": user})
        body = {"model": model, "max_tokens": max_tokens, "stream": True,
                # cache the (long, constant) system prompt between calls
                "system": [{"type": "text", "text": system,
                            "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": content}]}
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        async with _client(transport) as c:
            async with c.stream("POST", f"{base_url}/v1/messages", headers=headers,
                                json=body) as r:
                if r.status_code >= 400:
                    await r.aread()
                    _raise_http(r, "Anthropic")
                async for ev in _sse_data(r):
                    if ev.get("type") == "content_block_delta":
                        d = ev.get("delta", {})
                        if d.get("type") == "text_delta":
                            yield d.get("text", "")
                    elif ev.get("type") == "error":
                        raise RuntimeError(f"Anthropic error: {ev.get('error')}")
    return _stream


def anthropic_complete(model: str, transport: Any = None, **kw) -> CompleteFn:
    return _collect(anthropic_stream(model, transport=transport, **kw))


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI Chat Completions (and compatible servers)
# ─────────────────────────────────────────────────────────────────────────────

def openai_compatible_stream(model: str, base_url: str = "https://api.openai.com/v1",
                             api_key: Optional[str] = None, max_tokens: int = 1024,
                             transport: Any = None,
                             token_field: str = "max_tokens") -> StreamFn:
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    base_url = base_url.rstrip("/")

    async def _stream(system: str, user: str, image: Optional[bytes]) -> AsyncIterator[str]:
        if image:
            content: Any = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {
                    "url": f"data:{image_mime(image)};base64,{_b64(image)}"}},
            ]
        else:
            content = user
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"
        body = {"model": model, token_field: max_tokens, "stream": True,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": content}]}
        async with _client(transport) as c:
            async with c.stream("POST", f"{base_url}/chat/completions", headers=headers,
                                json=body) as r:
                if r.status_code >= 400:
                    await r.aread()
                    _raise_http(r, "The model API")
                async for ev in _sse_data(r):
                    for choice in ev.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            yield text
    return _stream


def openai_compatible_complete(model: str, transport: Any = None, **kw) -> CompleteFn:
    return _collect(openai_compatible_stream(model, transport=transport, **kw))


# ─────────────────────────────────────────────────────────────────────────────
# Claude Code CLI: use the user's own Claude subscription as the brain
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _Proc:
    proc: Any
    system: str = ""
    turns: int = 0
    busy: bool = False
    retire: bool = False


class ClaudeCodeSession:
    """Drives ``claude -p`` in streaming-JSON mode as the agent's brain.

    Speed tricks:

    * Processes are kept warm, so there is no CLI startup per decision.
    * Replies stream back token by token; the policy runs each action as soon
      as it is written.
    * Once the policy has all the actions it stops reading, and that process
      finishes its turn (Claude Code adds ~1-2 s of wrap-up after the answer)
      in the background while the next decision goes to another warm process.
    * Each screenshot stays in its process's conversation, so a process is
      replaced after ``turns_per_process`` decisions or when a new task starts.
      Replacements are started ahead of time.

    Tools are disabled: Claude Code is purely the brain; the loop (behind its
    safety gate) is what touches the computer. Auth is whatever your ``claude``
    CLI uses, so log in once with your Claude subscription and this uses it.
    """

    def __init__(self, model: Optional[str] = None, effort: Optional[str] = "low",
                 turns_per_process: int = 6, executable: str = "claude",
                 extra_args: Optional[List[str]] = None, timeout: float = 120.0,
                 warm_spare: bool = True, pool_size: int = 2):
        self.model = model
        self.effort = effort
        self.turns_per_process = max(1, turns_per_process)
        self.executable = executable
        self.extra_args = list(extra_args or [])
        self.timeout = timeout
        self.warm_spare = warm_spare
        self.pool_size = max(1, pool_size)
        self._procs: List[_Proc] = []
        self._spawning: List["asyncio.Task[_Proc]"] = []
        self._drains: set = set()
        self._lock = asyncio.Lock()
        self._freed = asyncio.Event()
        self._cwd = tempfile.mkdtemp(prefix="live-agent-")  # keep project files out of context
        self.last_usage: Dict[str, Any] = {}

    def argv(self, system: str) -> List[str]:
        args = [self.executable, "-p", "--input-format", "stream-json",
                "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                "--tools", "", "--no-session-persistence", "--strict-mcp-config",
                "--system-prompt", system]
        if self.model:
            args += ["--model", self.model]
        if self.effort:
            args += ["--effort", self.effort]
        return args + self.extra_args

    async def _spawn(self, system: str) -> _Proc:
        if shutil.which(self.executable) is None and not os.path.exists(self.executable):
            raise RuntimeError("Claude Code CLI not found: install it and run `claude` once to log in")
        proc = await asyncio.create_subprocess_exec(
            *self.argv(system), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            cwd=self._cwd, limit=32 * 1024 * 1024)
        p = _Proc(proc=proc, system=system)
        self._procs.append(p)
        return p

    def _usable(self, p: _Proc, system: str) -> bool:
        return (not p.busy and not p.retire and p.proc.returncode is None
                and p.system == system and p.turns < self.turns_per_process)

    async def _reap(self) -> None:
        for p in list(self._procs):
            if not p.busy and (p.retire or p.proc.returncode is not None
                               or p.turns >= self.turns_per_process):
                self._procs.remove(p)
                await self._kill(p)

    def _ensure_spare(self, system: str) -> None:
        if not self.warm_spare:
            return
        self._spawning = [t for t in self._spawning if not t.done()]
        idle = sum(1 for p in self._procs if self._usable(p, system))
        if idle + len(self._spawning) < 1 and len(self._procs) < self.pool_size + 1:
            self._spawning.append(asyncio.ensure_future(self._spawn(system)))

    async def _acquire(self, system: str) -> _Proc:
        deadline = time.monotonic() + self.timeout
        while True:
            async with self._lock:
                await self._reap()
                p = next((p for p in self._procs if self._usable(p, system)), None)
                if p is None:
                    pending = [t for t in self._spawning if not t.done()]
                    busy = sum(1 for q in self._procs if q.busy)
                    if not pending and busy < self.pool_size:
                        p = await self._spawn(system)
                if p is not None:
                    p.busy = True
                    p.turns += 1
                    self._freed.clear()
                    self._ensure_spare(system)
                    return p
            if time.monotonic() > deadline:
                raise RuntimeError("no Claude Code process became free in time")
            # wait for a spare to come up or a busy process to finish its turn
            waiters = [asyncio.ensure_future(self._freed.wait())] + \
                      [t for t in self._spawning if not t.done()]
            done, _ = await asyncio.wait(waiters, timeout=0.5,
                                         return_when=asyncio.FIRST_COMPLETED)
            waiters[0].cancel()

    def _release(self, p: _Proc, ok: bool) -> None:
        p.busy = False
        if not ok:
            p.retire = True
        self._freed.set()

    async def _read_until_result(self, p: _Proc, deadline: float) -> AsyncIterator[Dict[str, Any]]:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Claude Code did not answer in time")
            try:
                line = await asyncio.wait_for(p.proc.stdout.readline(), remaining)
            except asyncio.TimeoutError:
                continue
            if not line:
                raise RuntimeError("Claude Code stopped unexpectedly. If this keeps happening, "
                                   "run `claude` in another terminal to check it works")
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield m
            if m.get("type") == "result":
                return

    async def _drain(self, p: _Proc, deadline: float) -> None:
        ok = False
        try:
            async for m in self._read_until_result(p, deadline):
                if m.get("type") == "result":
                    ok = not m.get("is_error")
        except Exception:
            ok = False
        finally:
            self._release(p, ok)

    async def stream(self, system: str, user: str, image: Optional[bytes]) -> AsyncIterator[str]:
        p = await self._acquire(system)
        content: List[Dict[str, Any]] = []
        if image:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": image_mime(image), "data": _b64(image)}})
        content.append({"type": "text", "text": user})
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        deadline = time.monotonic() + self.timeout
        finished = False
        try:
            p.proc.stdin.write((json.dumps(msg) + "\n").encode())
            await p.proc.stdin.drain()
            async for m in self._read_until_result(p, deadline):
                t = m.get("type")
                if t == "stream_event":
                    ev = m.get("event") or {}
                    if ev.get("type") == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta" and d.get("text"):
                            yield d["text"]
                elif t == "result":
                    finished = True
                    self.last_usage = m.get("usage") or {}
                    self._release(p, not m.get("is_error"))
                    if m.get("is_error"):
                        msg = str(m.get("result") or m.get("subtype"))
                        if is_auth_problem(msg):
                            raise ModelAuthError(f"{CLAUDE_CODE_LOGIN_HINT} ({msg[:120]})")
                        raise RuntimeError(f"Claude Code error: {msg}")
        except (Exception, asyncio.CancelledError):
            if not finished:
                finished = True
                self._release(p, False)
            raise
        finally:
            if not finished:
                # The caller stopped reading early (it has its actions). Let this
                # process finish its turn in the background; others serve meanwhile.
                task = asyncio.ensure_future(self._drain(p, deadline))
                self._drains.add(task)
                task.add_done_callback(self._drains.discard)

    async def complete(self, system: str, user: str, image: Optional[bytes]) -> str:
        return "".join([d async for d in self.stream(system, user, image)])

    async def new_task(self) -> None:
        """Next decision starts in a fresh conversation (no old screenshots)."""
        async with self._lock:
            for p in self._procs:
                if p.turns > 0:
                    p.retire = True
            await self._reap()

    async def warm_up(self, system: str) -> None:
        """Start processes ahead of the first command so it answers immediately."""
        async with self._lock:
            if not any(self._usable(p, system) for p in self._procs):
                await self._spawn(system)
            self._ensure_spare(system)

    @staticmethod
    async def _kill(p: _Proc) -> None:
        if p.proc.returncode is None:
            try:
                p.proc.stdin.close()
            except Exception:
                pass
            try:
                p.proc.terminate()
                await asyncio.wait_for(p.proc.wait(), 5)
            except Exception:
                try:
                    p.proc.kill()
                except Exception:
                    pass

    async def close(self) -> None:
        for t in list(self._drains):
            t.cancel()
        for t in self._spawning:
            try:
                await t
            except Exception:
                pass
        self._spawning = []
        for p in self._procs:
            await self._kill(p)
        self._procs = []
        shutil.rmtree(self._cwd, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# Any CLI (text only)
# ─────────────────────────────────────────────────────────────────────────────

def command_complete(command: str, timeout: float = 120.0) -> CompleteFn:
    """Run a CLI per decision: system + prompt on stdin, reply on stdout. Text only."""
    argv = shlex.split(command)

    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(f"{system}\n\n{user}\n".encode()),
                                              timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError(f"model command timed out after {timeout}s")
        if proc.returncode != 0:
            raise RuntimeError(f"model command failed: {err.decode(errors='replace')[:300]}")
        return out.decode(errors="replace")
    return _complete


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelHandle:
    spec: str
    stream: Optional[StreamFn] = None
    complete: Optional[CompleteFn] = None
    vision: bool = True
    session: Optional[ClaudeCodeSession] = None

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()

    def policy(self, **kw) -> ModelStreamingPolicy:
        on_reset = self.session.new_task if self.session is not None else None
        return ModelStreamingPolicy(complete=self.complete, stream=self.stream,
                                    send_images=self.vision, on_reset=on_reset, **kw)


def make_model(spec: str, transport: Any = None, **kw) -> ModelHandle:
    """Build a model from ``provider:model``. See the module docstring."""
    provider, _, rest = spec.partition(":")
    provider = provider.lower().strip()
    rest = rest.strip()
    if provider in ("claude-code", "claudecode", "cc"):
        rest, _, effort = rest.partition("@")       # claude-code:opus@high
        if effort:
            if effort not in EFFORTS:
                raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, got {effort!r}")
            kw["effort"] = effort
        s = ClaudeCodeSession(model=rest.strip() or None, **kw)
        return ModelHandle(spec, stream=s.stream, complete=s.complete, session=s)
    if provider in ("chatgpt", "codex"):
        from .chatgpt import chatgpt_complete
        return ModelHandle(spec, complete=chatgpt_complete(rest or None))
    if not rest:
        raise ValueError(f"model spec must look like provider:model, got {spec!r}")
    if provider in ("anthropic", "claude"):
        st = anthropic_stream(rest, transport=transport, **kw)
    elif provider in ("openai", "gpt"):
        st = openai_compatible_stream(rest, transport=transport,
                                      token_field="max_completion_tokens", **kw)
    elif provider == "gemini":
        st = openai_compatible_stream(
            rest, base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", ""),
            transport=transport, **kw)
    elif provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        st = openai_compatible_stream(rest, base_url=f"{host}/v1", api_key="",
                                      transport=transport, **kw)
    elif provider in ("compat", "openai-compatible"):
        base = os.environ.get("OPENAI_BASE_URL")
        if not base:
            raise ValueError("compat: needs OPENAI_BASE_URL (e.g. https://openrouter.ai/api/v1)")
        st = openai_compatible_stream(rest, base_url=base, transport=transport, **kw)
    elif provider in ("cmd", "command"):
        return ModelHandle(spec, complete=command_complete(rest), vision=False)
    else:
        raise ValueError(f"unknown model provider {provider!r}")
    return ModelHandle(spec, stream=st, complete=_collect(st))


def make_complete(spec: str, transport: Any = None) -> CompleteFn:
    """Back-compat helper: a non-streaming ``CompleteFn`` for ``spec``."""
    h = make_model(spec, transport=transport)
    assert h.complete is not None
    return h.complete


def is_vision(spec: str) -> bool:
    return spec.partition(":")[0].lower() not in ("cmd", "command")
