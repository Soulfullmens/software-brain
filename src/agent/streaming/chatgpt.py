"""
chatgpt.py — use your ChatGPT plan as the brain, with no API key.

    python live_agent.py --login chatgpt            # one time: opens the ChatGPT sign-in in your browser
    python live_agent.py --model chatgpt:           # or chatgpt:<model>

It runs the Codex CLI you signed in with (`npm i -g @openai/codex`), locked down:
no shell, no apps, no browser, no plugins or MCP servers, read-only sandbox in an
empty temporary folder, nothing saved (ephemeral). Each decision is one
`codex exec` call that gets the screenshot and returns the action JSON.

Usage counts against your ChatGPT plan's limits. Check OpenAI's terms for
automated use.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
from typing import Callable, List, Optional

from .models import ModelAuthError, is_auth_problem

CHATGPT_LOGIN_HINT = ("ChatGPT is not signed in for the Codex CLI. Run: python live_agent.py "
                      "--login chatgpt (or `codex login`), then try again.")

LOCKDOWN = ["--disable", "shell_tool", "--disable", "apps", "--disable", "browser_use",
            "--disable", "plugins", "--disable", "image_generation", "--disable", "memories"]


def codex_path(which: Callable[[str], Optional[str]] = shutil.which) -> Optional[str]:
    return which("codex")


def codex_argv(codex: str, workdir: str, out_file: str, model: Optional[str] = None,
               image: Optional[str] = None) -> List[str]:
    argv = [codex, "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
            "--ignore-rules", "--sandbox", "read-only", "--color", "never",
            "-C", workdir, "-o", out_file, *LOCKDOWN]
    if model:
        argv += ["-m", model]
    if image:
        argv += ["-i", image]
    return argv + ["-"]          # prompt on stdin


def chatgpt_complete(model: Optional[str] = None, timeout: float = 120.0,
                     codex: Optional[str] = None):
    """A ``CompleteFn`` backed by ``codex exec``."""

    async def _complete(system: str, user: str, image: Optional[bytes]) -> str:
        exe = codex or codex_path()
        if not exe:
            raise RuntimeError("chatgpt: needs the Codex CLI: npm i -g @openai/codex, "
                               "then python live_agent.py --login chatgpt")
        with tempfile.TemporaryDirectory(prefix="sb-codex-") as tmp:
            out_file = os.path.join(tmp, "reply.txt")
            img = None
            if image:
                from .models import image_mime
                img = os.path.join(tmp, "screen." + ("png" if image_mime(image) == "image/png" else "jpg"))
                with open(img, "wb") as f:
                    f.write(image)
            prompt = (f"{system}\n\nDo not run commands or use tools. Reply with the answer "
                      f"only.\n\n{user}\n")
            proc = await asyncio.create_subprocess_exec(
                *codex_argv(exe, tmp, out_file, model, img),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout)
            except asyncio.TimeoutError:
                proc.kill()
                raise RuntimeError(f"chatgpt: no answer after {timeout:.0f}s")
            text = ""
            if os.path.exists(out_file):
                with open(out_file, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            if proc.returncode != 0 or not text.strip():
                msg = (err or out).decode(errors="replace")[-400:]
                if is_auth_problem(msg) or "login" in msg.lower():
                    raise ModelAuthError(f"{CHATGPT_LOGIN_HINT} ({msg.strip()[-160:]})")
                raise RuntimeError(f"chatgpt: codex failed: {msg.strip()}")
            return text
    return _complete


def login_status(codex: Optional[str] = None, run=subprocess.run) -> Optional[bool]:
    """True signed in, False not, None when the Codex CLI isn't installed."""
    exe = codex or codex_path()
    if not exe:
        return None
    try:
        r = run([exe, "login", "status"], capture_output=True, text=True, timeout=20)
    except Exception:
        return False
    out = (r.stdout + r.stderr).lower()
    return r.returncode == 0 and "not logged in" not in out


def login(codex: Optional[str] = None, run=subprocess.run) -> int:
    """Opens the ChatGPT sign-in (browser) through `codex login`."""
    exe = codex or codex_path()
    if not exe:
        print("Install the Codex CLI first:  npm i -g @openai/codex")
        return 2
    print("Opening the ChatGPT sign-in in your browser… (Software Brain never sees your "
          "password; Codex keeps the login.)")
    return run([exe, "login"]).returncode
