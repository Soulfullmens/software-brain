"""Knowing which window is the agent's own control terminal.

The terminal you type commands into is also a window on the screen. If the
model mistakes it for the app it should use, it types into the agent's own
input: its text gets mixed into your commands and can even answer the
agent's own safety questions. So the safety gate never lets the agent type,
press keys or click in that window.

On Windows the terminal is the foreground window when the agent starts (you
just pressed Enter there); its handle and rectangle come from user32. On
other systems the window title at startup is used instead.
"""
from __future__ import annotations

import sys
from typing import Callable, Optional, Tuple


def foreground_window() -> Optional[int]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        return int(ctypes.windll.user32.GetForegroundWindow()) or None
    except Exception:
        return None


def window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """(left, top, right, bottom) in screen pixels, or None if minimized/gone."""
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
            return None
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        return r.left, r.top, r.right, r.bottom
    except Exception:
        return None


def make_dpi_aware() -> None:
    """Make Windows report real pixels, so window rectangles, screenshots,
    clicks and the on-screen overlay all use the same coordinates."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class OwnTerminal:
    def __init__(self, hwnd: Optional[int] = None, title: Optional[str] = None,
                 title_fn: Optional[Callable[[], Optional[str]]] = None):
        self.hwnd = hwnd
        self.title = title
        self.title_fn = title_fn

    @classmethod
    def capture(cls, title_fn: Optional[Callable[[], Optional[str]]] = None) -> "OwnTerminal":
        """Call at startup, while the terminal is still the window in front."""
        hwnd = foreground_window()
        title = None
        if hwnd is None and title_fn is not None:
            try:
                title = title_fn()
            except Exception:
                title = None
        return cls(hwnd, title, title_fn)

    @property
    def known(self) -> bool:
        return bool(self.hwnd or self.title)

    def focused(self) -> bool:
        if self.hwnd:
            return foreground_window() == self.hwnd
        if self.title and self.title_fn:
            try:
                return self.title_fn() == self.title
            except Exception:
                return False
        return False

    def contains(self, x: float, y: float) -> bool:
        if not self.hwnd:
            return self.focused()      # no geometry: assume clicks land in it when in front
        r = window_rect(self.hwnd)
        return r is not None and r[0] <= x < r[2] and r[1] <= y < r[3]
