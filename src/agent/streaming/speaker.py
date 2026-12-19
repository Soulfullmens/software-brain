"""
speaker.py — the agent says its answers out loud, offline, with no key.

Uses the voice already on your computer: Windows' built-in speech (through
PowerShell, nothing to install), macOS `say`, or espeak-ng / spd-say on Linux.
A new reply cuts off the old one; talking, the push-to-talk key or Esc twice
stop it at once. While it speaks, the microphone ignores what it hears, so the
agent never takes its own voice as a command.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
from typing import List, Optional

PS_SPEAK = ("Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Speak([Console]::In.ReadToEnd())")


def speech_command(platform: str = sys.platform, which=shutil.which) -> Optional[List[str]]:
    """The command that reads text from stdin and speaks it, or None."""
    if platform.startswith("win"):
        ps = which("powershell") or which("pwsh")
        return [ps, "-NoProfile", "-NonInteractive", "-Command", PS_SPEAK] if ps else None
    if platform == "darwin":
        return ["say", "-f", "-"] if which("say") else None
    for cmd in (["espeak-ng", "--stdin"], ["espeak", "--stdin"]):
        if which(cmd[0]):
            return cmd
    if which("spd-say"):
        return ["spd-say", "-e", "-w"]
    return None


def speakable(text: str, limit: int = 400) -> str:
    """Strip code, paths and JSON noise; keep it short enough to listen to."""
    t = re.sub(r"`[^`]*`", "", text)
    t = re.sub(r"https?://\S+", "a link", t)
    t = re.sub(r"[{}\[\]<>|*_#]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        cut = t[:limit]
        t = cut[: cut.rfind(". ") + 1] or cut
    return t


class Speaker:
    def __init__(self, command: Optional[List[str]] = None, popen=subprocess.Popen):
        self.command = command if command is not None else speech_command()
        self._popen = popen
        self._proc = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return bool(self.command)

    @property
    def speaking(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    def say(self, text: str) -> bool:
        text = speakable(text)
        if not text or not self.command:
            return False
        with self._lock:
            self._stop_locked()
            try:
                self._proc = self._popen(self.command, stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._proc.stdin.write(text.encode("utf-8", "replace"))
                self._proc.stdin.close()
                return True
            except Exception:
                self._proc = None
                return False

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
