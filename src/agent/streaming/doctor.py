"""
doctor.py — check what Software Brain needs on this computer, in plain words.

    python live_agent.py --doctor          # quick checks, sends nothing anywhere
    python live_agent.py --doctor --ping   # also asks the `claude` CLI to reply (uses your plan)

Each check says what is wrong and the exact command that fixes it. API keys are
reported by name only, never by value.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class Check:
    group: str
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    optional: bool = False


# (import name, pip name, what it is for)
CORE = [("httpx", "httpx", "talking to model APIs"),
        ("mss", "mss", "fast screen capture"),
        ("PIL", "pillow", "screenshots"),
        ("pyautogui", "pyautogui", "mouse and keyboard"),
        ("pyperclip", "pyperclip", "typing non-English text")]
OPTIONAL = [("pynput", "pynput", "Esc twice = emergency stop", "live"),
            ("faster_whisper", "faster-whisper", "voice (--voice)", "live-voice"),
            ("sounddevice", "sounddevice", "microphone (--voice)", "live-voice"),
            ("websockets", "websockets", "Live mode (--live)", "live-voice"),
            ("mediapipe", "mediapipe", "hand pointing (--camera)", "live-camera"),
            ("cv2", "opencv-python", "webcam (--camera)", "live-camera"),
            ("docx", "python-docx", "reading/tailoring .docx resumes", "live-jobs"),
            ("pypdf", "pypdf", "reading .pdf resumes", "live-jobs")]
KEYS = [("ANTHROPIC_API_KEY", "anthropic:<model>"),
        ("OPENAI_API_KEY", "openai:<model>"),
        ("GEMINI_API_KEY", "gemini:<model>"),
        ("GOOGLE_API_KEY", "gemini:<model>"),
        ("OPENAI_BASE_URL", "compat:<model> (OpenRouter, Groq, LM Studio…)")]


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def check_python() -> Check:
    v = sys.version_info
    ok = v >= (3, 10)
    return Check("System", "Python", ok, f"{platform.python_version()} on {platform.system()}",
                 "" if ok else "install Python 3.10 or newer from python.org")


def check_packages(has: Callable[[str], bool] = _has) -> List[Check]:
    out = []
    missing = [pip for mod, pip, _ in CORE if not has(mod)]
    for mod, pip, why in CORE:
        out.append(Check("Packages", pip, has(mod), why,
                         "" if has(mod) else "pip install " + " ".join(missing)))
    for mod, pip, why, extra in OPTIONAL:
        ok = has(mod)
        out.append(Check("Optional", pip, ok, why,
                         "" if ok else f'pip install {pip}   (or: pip install -e ".[{extra}]")',
                         optional=True))
    tk = has("tkinter")
    out.append(Check("Optional", "tkinter", tk, "live on-screen panel",
                     "" if tk else "reinstall Python with Tcl/Tk (Linux: sudo apt install python3-tk)",
                     optional=True))
    return out


def check_screen() -> Check:
    if not _has("mss"):
        return Check("System", "Screen capture", False, "mss is not installed", "pip install mss")
    try:
        import mss  # type: ignore
        with mss.mss() as sct:
            mon = sct.monitors[1]
            sct.grab(mon)
        return Check("System", "Screen capture", True, f"{mon['width']}x{mon['height']}")
    except Exception as e:
        fix = ("macOS: System Settings > Privacy & Security > Screen Recording, allow your "
               "terminal" if sys.platform == "darwin" else
               "run it on a desktop session (not over plain SSH)")
        return Check("System", "Screen capture", False, str(e)[:120], fix)


def check_claude_cli(ping: bool = False,
                     run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                     which: Callable[[str], Optional[str]] = shutil.which) -> Check:
    path = which("claude")
    if not path:
        return Check("Models", "Claude Code (claude-code:)", False, "the `claude` command was not found",
                     "install Claude Code (https://claude.com/claude-code), then run `claude` once and /login",
                     optional=True)
    if not ping:
        return Check("Models", "Claude Code (claude-code:)", True,
                     f"found at {path}; add --ping to test the login", optional=True)
    try:
        r = run([path, "-p", "Reply with the single word OK."], capture_output=True, text=True,
                timeout=60)
        text = (r.stdout + r.stderr).strip()
    except Exception as e:
        return Check("Models", "Claude Code (claude-code:)", False, f"could not run: {e}", optional=True)
    if r.returncode == 0 and text:
        return Check("Models", "Claude Code (claude-code:)", True, "logged in and answering", optional=True)
    low = text.lower()
    if "401" in low or "auth" in low or "login" in low or "token" in low:
        return Check("Models", "Claude Code (claude-code:)", False, "not logged in (or the login expired)",
                     "run `claude`, type /login, finish signing in, then /exit", optional=True)
    return Check("Models", "Claude Code (claude-code:)", False, text[:160] or f"exit code {r.returncode}",
                 optional=True)


def check_chatgpt(status: Optional[Callable[[], Optional[bool]]] = None) -> Check:
    from .chatgpt import login_status
    st = (status or login_status)()
    name = "ChatGPT plan (chatgpt:)"
    if st is None:
        return Check("Models", name, False, "the Codex CLI is not installed",
                     "npm i -g @openai/codex, then python live_agent.py --login chatgpt", optional=True)
    if st:
        return Check("Models", name, True, "signed in through the Codex CLI", optional=True)
    return Check("Models", name, False, "not signed in",
                 "python live_agent.py --login chatgpt", optional=True)


def check_uiautomation(platform: str = sys.platform, has: Callable[[str], bool] = None) -> Optional[Check]:
    if not platform.startswith("win"):
        return None
    ok = (has or _has)("uiautomation")
    return Check("Optional", "uiautomation", ok, "reads app buttons; Background mode",
                 "" if ok else "pip install uiautomation", optional=True)


def check_keys(env: Dict[str, str] = os.environ) -> List[Check]:
    return [Check("Models", name, bool(env.get(name)),
                  f"set, for {use}" if env.get(name) else f"not set (needed only for {use})",
                  optional=True)
            for name, use in KEYS]


def check_ollama(get: Optional[Callable[[str], List[str]]] = None) -> Check:
    def default_get(url: str) -> List[str]:
        import json
        import urllib.request
        with urllib.request.urlopen(url, timeout=0.8) as r:  # local only
            return [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
    try:
        models = (get or default_get)("http://127.0.0.1:11434/api/tags")
    except Exception:
        return Check("Models", "Ollama (free, local)", False, "not running on this computer",
                     "install from ollama.com, then: ollama pull qwen2.5vl", optional=True)
    vision = [m for m in models if any(k in m for k in ("vl", "llava", "vision", "gemma3", "moondream"))]
    if not vision:
        return Check("Models", "Ollama (free, local)", False,
                     f"running, but no vision model ({len(models)} models installed)",
                     "ollama pull qwen2.5vl", optional=True)
    return Check("Models", "Ollama (free, local)", True, "vision models: " + ", ".join(vision[:3]),
                 optional=True)


def check_speaker(command=None) -> Check:
    from .speaker import speech_command
    cmd = command if command is not None else speech_command()
    return Check("Optional", "spoken replies", bool(cmd), "--speak",
                 "" if cmd else "Linux: sudo apt install espeak-ng", optional=True)


def check_home(home: Optional[str] = None) -> Check:
    home = home or os.path.join(os.path.expanduser("~"), ".software-brain")
    try:
        os.makedirs(home, exist_ok=True)
        probe = os.path.join(home, ".doctor")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return Check("System", "Memory folder", True, home)
    except Exception as e:
        return Check("System", "Memory folder", False, f"{home}: {e}", "check folder permissions")


def run_checks(ping: bool = False) -> List[Check]:
    checks = [check_python(), check_home(), check_screen()]
    checks += check_packages()
    checks.append(check_speaker())
    ui = check_uiautomation()
    if ui is not None:
        checks.append(ui)
    checks.append(check_claude_cli(ping))
    checks.append(check_chatgpt())
    checks += check_keys()
    checks.append(check_ollama())
    return checks


def suggest(checks: List[Check]) -> str:
    by = {c.name: c for c in checks}
    if by.get("Claude Code (claude-code:)") and by["Claude Code (claude-code:)"].ok:
        return "python live_agent.py --model claude-code:haiku"
    if by.get("ChatGPT plan (chatgpt:)") and by["ChatGPT plan (chatgpt:)"].ok:
        return "python live_agent.py --model chatgpt:"
    if by.get("ANTHROPIC_API_KEY") and by["ANTHROPIC_API_KEY"].ok:
        return "python live_agent.py --fast anthropic:claude-haiku-5-5 --strong anthropic:claude-sonnet-5-5"
    if by.get("GEMINI_API_KEY") and by["GEMINI_API_KEY"].ok or by.get("GOOGLE_API_KEY") and by["GOOGLE_API_KEY"].ok:
        return "python live_agent.py --model gemini:gemini-flash-latest"
    if by.get("Ollama (free, local)") and by["Ollama (free, local)"].ok:
        return "python live_agent.py --model ollama:qwen2.5vl"
    if by.get("OPENAI_API_KEY") and by["OPENAI_API_KEY"].ok:
        return "python live_agent.py --model openai:<vision model>"
    return "python live_agent.py --demo      # no model yet: a scripted dry run"


def report(checks: List[Check]) -> str:
    lines = ["Software Brain doctor", ""]
    group = None
    for c in checks:
        if c.group != group:
            group = c.group
            lines.append(group)
        mark = "✓" if c.ok else ("·" if c.optional else "✗")
        lines.append(f"  {mark} {c.name}: {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"      fix: {c.fix}")
    problems = [c for c in checks if not c.ok and not c.optional]
    models = [c for c in checks if c.group == "Models" and c.ok]
    lines.append("")
    if problems:
        lines.append(f"{len(problems)} thing(s) to fix before it can run (✗ above).")
    elif not models:
        lines.append("Ready, but no model is set up yet: try the demo, or set up one model above.")
    else:
        lines.append("Ready.")
    lines.append("Try:  " + suggest(checks))
    return "\n".join(lines)


def main(ping: bool = False) -> int:
    checks = run_checks(ping)
    print(report(checks))
    return 1 if any(not c.ok and not c.optional for c in checks) else 0
