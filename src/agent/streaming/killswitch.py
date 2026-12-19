"""
killswitch.py — press Esc twice within a second to stop the agent at once.

Works anywhere on the desktop (a global keyboard hook via ``pynput``), so it still
works when the agent has focused another app. The agent's own Esc presses (it uses
Esc to close pop-ups) are ignored: the loop tells the switch just before it sends one.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional


class DoubleEsc:
    """Pure timing logic, separate from the keyboard hook so it can be tested."""

    def __init__(self, window: float = 1.0, agent_grace: float = 0.6):
        self.window = window            # two presses within this many seconds
        self.agent_grace = agent_grace  # ignore Esc this soon after the agent sent one
        self._last_human: Optional[float] = None
        self._agent_until = 0.0

    def agent_pressing(self, now: Optional[float] = None) -> None:
        self._agent_until = (now if now is not None else time.monotonic()) + self.agent_grace

    def press(self, now: Optional[float] = None) -> bool:
        """Record one Esc press; True when it completes a human double press."""
        now = now if now is not None else time.monotonic()
        if now < self._agent_until:
            return False
        if self._last_human is not None and now - self._last_human <= self.window:
            self._last_human = None
            return True
        self._last_human = now
        return False


class EscKillSwitch:
    """Global Esc-Esc listener. ``on_trigger`` is called from the hook's thread."""

    def __init__(self, on_trigger: Callable[[], None], timing: Optional[DoubleEsc] = None):
        self.on_trigger = on_trigger
        self.timing = timing or DoubleEsc()
        self._listener = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        try:
            from pynput import keyboard  # type: ignore
        except Exception:
            return False

        def on_press(key) -> None:
            if key == keyboard.Key.esc:
                with self._lock:
                    hit = self.timing.press()
                if hit:
                    self.on_trigger()
        try:
            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.daemon = True
            self._listener.start()
            return True
        except Exception:       # no display / no permission
            self._listener = None
            return False

    def agent_pressing(self) -> None:
        with self._lock:
            self.timing.agent_pressing()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


def is_agent_esc(kind: str, params: dict) -> bool:
    return kind == "key" and "esc" in str(params.get("key", "")).lower()
