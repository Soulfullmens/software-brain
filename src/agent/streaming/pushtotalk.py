"""
pushtotalk.py — hold a key combination (Ctrl+Space by default) to talk.

While it's held the microphone feeds the agent; on release the utterance is
sent at once, with no waiting for silence. Nothing said with the key up reaches
the agent, so a TV or a conversation in the room can't become a command.
"""
from __future__ import annotations

from typing import Callable, Optional, Set


class HoldCombo:
    """Pure key-state logic: ``down(name)`` / ``up(name)`` return the new talking
    state when it changes, else None. Names: "ctrl", "space", "alt", "shift"…"""

    def __init__(self, combo: str = "ctrl+space"):
        self.keys: Set[str] = {k.strip().lower() for k in combo.split("+") if k.strip()}
        if not self.keys:
            raise ValueError("empty push-to-talk combo")
        self._held: Set[str] = set()
        self.talking = False

    def down(self, name: str) -> Optional[bool]:
        self._held.add(name)
        if not self.talking and self.keys <= self._held:
            self.talking = True
            return True
        return None

    def up(self, name: str) -> Optional[bool]:
        self._held.discard(name)
        if self.talking and name in self.keys:
            self.talking = False
            return False
        return None


def key_name(key) -> Optional[str]:
    """pynput key -> our name."""
    try:
        from pynput import keyboard  # type: ignore
    except Exception:
        return None
    K = keyboard.Key
    groups = {"ctrl": (K.ctrl, K.ctrl_l, K.ctrl_r), "alt": (K.alt, K.alt_l, K.alt_r),
              "shift": (K.shift, K.shift_l, K.shift_r), "space": (K.space,),
              "cmd": (K.cmd, K.cmd_l, K.cmd_r)}
    for name, keys in groups.items():
        if key in keys:
            return name
    for i in range(1, 13):
        if key == getattr(K, f"f{i}", None):
            return f"f{i}"
    ch = getattr(key, "char", None)
    return ch.lower() if ch else None


class PushToTalk:
    """Global hold-to-talk hotkey. ``on_change(bool)`` runs on the hook's thread."""

    def __init__(self, on_change: Callable[[bool], None], combo: str = "ctrl+space"):
        self.combo = HoldCombo(combo)
        self.on_change = on_change
        self._listener = None

    def start(self) -> bool:
        try:
            from pynput import keyboard  # type: ignore
        except Exception:
            return False

        def press(key):
            n = key_name(key)
            if n and (r := self.combo.down(n)) is not None:
                self.on_change(r)

        def release(key):
            n = key_name(key)
            if n and (r := self.combo.up(n)) is not None:
                self.on_change(r)
        try:
            self._listener = keyboard.Listener(on_press=press, on_release=release)
            self._listener.daemon = True
            self._listener.start()
            return True
        except Exception:
            self._listener = None
            return False

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
