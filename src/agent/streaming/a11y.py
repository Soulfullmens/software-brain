"""
a11y.py — read the app's structure, act without the mouse, capture only one app.

Accessibility-tree targeting
    The app in front tells us its buttons, fields and links (names, roles,
    positions) through the operating system's accessibility API. The model gets a
    short list of them and can say ``click_element {"name": "Save"}`` instead of
    guessing pixels. If the name isn't found, it falls back to the screenshot.

Background mode (``--background``)
    Buttons are pressed through the accessibility API (Invoke) and text is set
    directly into fields, so your mouse pointer stays where it is and you can keep
    working. Pixel clicks and simple keys are posted to the window instead of
    moving the real cursor. Shortcuts with ctrl/alt/win need the real keyboard
    (normal mode) and are refused here with a clear message.

Private mode (``--private "Notepad"``)
    Only that app's window is captured; anything else on screen is never seen.
    When another window is in front, the frame is blanked. Clicks outside the
    window and app-switching keys are refused.

Windows: full support (UI Automation, via ``pip install uiautomation``; the
Win32 parts use ctypes). macOS and Linux: the tree is not read yet, so the agent
uses screenshots as before; Private mode works where window positions can be read.
"""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .events import Action, ActionKind

Rect = Tuple[int, int, int, int]        # x, y, w, h

INTERACTIVE = {"button", "edit", "hyperlink", "link", "menuitem", "checkbox", "radiobutton",
               "combobox", "tabitem", "listitem", "treeitem", "splitbutton", "text field",
               "slider", "spinner", "document"}


@dataclass
class Element:
    name: str
    role: str
    rect: Rect
    enabled: bool = True
    handle: Any = None

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.rect
        return x + w // 2, y + h // 2


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def match_score(el: Element, name: str, role: Optional[str] = None) -> float:
    """1.0 exact name, less for partial matches, 0 for none."""
    want, have = _norm(name), _norm(el.name)
    if not want or not have:
        return 0.0
    if role and _norm(role) not in _norm(el.role):
        return 0.0
    if have == want:
        s = 1.0
    elif have.startswith(want) or want.startswith(have):
        s = 0.8
    elif want in have:
        s = 0.6
    else:
        wa, ha = set(want.split()), set(have.split())
        s = 0.5 * len(wa & ha) / len(wa) if wa else 0.0
    return s * (1.0 if el.enabled else 0.5)


def find(elements: List[Element], name: str, role: Optional[str] = None,
         min_score: float = 0.5) -> Optional[Element]:
    best, best_s = None, 0.0
    for el in elements:
        s = match_score(el, name, role)
        if s > best_s:
            best, best_s = el, s
    return best if best_s >= min_score else None


def summarize(elements: List[Element], title: str = "", limit: int = 40) -> str:
    """Short element list for the prompt (cheap: a few hundred tokens at most)."""
    seen, items = set(), []
    for el in elements:
        if not el.name.strip() or not el.enabled:
            continue
        key = (el.role, el.name)
        if key in seen:
            continue
        seen.add(key)
        items.append(f"{el.role} '{el.name.strip()[:40]}'")
        if len(items) >= limit:
            break
    if not items:
        return ""
    where = f" in '{title[:60]}'" if title else ""
    return (f"ELEMENTS{where} (press with click_element {{name}} or fill with set_text "
            f"{{name, text}}: more reliable than pixels): " + " · ".join(items))


# ── backends ─────────────────────────────────────────────────────────────

class A11yBackend:
    """No accessibility tree: everything falls back to screenshots."""
    available = False
    can_background = False

    def foreground_title(self) -> str:
        return ""

    def elements(self, max_items: int = 300, budget_s: float = 0.6) -> List[Element]:
        return []

    def invoke(self, el: Element) -> bool:
        return False

    def set_text(self, el: Element, text: str) -> bool:
        return False

    def element_at(self, x: int, y: int) -> Optional[Element]:
        return None

    def post_click(self, x: int, y: int, double: bool = False, button: str = "left") -> bool:
        return False

    def post_text(self, text: str) -> bool:
        return False

    def post_key(self, key: str) -> bool:
        return False

    def window_rect(self, title_part: str) -> Optional[Tuple[Rect, bool]]:
        """(rect, is_in_front) of the first window whose title contains ``title_part``."""
        try:
            import pygetwindow as gw  # type: ignore
            wins = [w for w in gw.getAllWindows() if title_part.lower() in (w.title or "").lower()]
            if not wins:
                return None
            w = wins[0]
            active = gw.getActiveWindow()
            front = active is not None and getattr(active, "title", None) == w.title
            return (int(w.left), int(w.top), int(w.width), int(w.height)), front
        except Exception:
            return None


VK = {"enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
      "backspace": 0x08, "delete": 0x2E, "space": 0x20, "up": 0x26, "down": 0x28,
      "left": 0x25, "right": 0x27, "home": 0x24, "end": 0x23, "pageup": 0x21,
      "pagedown": 0x22, **{f"f{i}": 0x6F + i for i in range(1, 13)}}


class WindowsBackend(A11yBackend):  # pragma: no cover - needs Windows
    """UI Automation (uiautomation package) for the tree; Win32 messages for posting."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.user32 = ctypes.windll.user32
        try:
            import uiautomation as auto  # type: ignore
            self.auto = auto
            self.available = True
            self.can_background = True
        except Exception:
            self.auto = None
            self.can_background = True      # posting still works without the tree

    def foreground_title(self) -> str:
        h = self.user32.GetForegroundWindow()
        buf = self.ct.create_unicode_buffer(512)
        self.user32.GetWindowTextW(h, buf, 512)
        return buf.value

    def elements(self, max_items=300, budget_s=0.6):
        if not self.auto:
            return []
        out: List[Element] = []
        t0 = time.monotonic()
        try:
            top = self.auto.GetForegroundControl()
            for c, depth in self.auto.WalkControl(top, includeTop=False, maxDepth=14):
                if time.monotonic() - t0 > budget_s or len(out) >= max_items:
                    break
                role = (c.ControlTypeName or "").replace("Control", "").lower()
                if role not in INTERACTIVE or c.IsOffscreen:
                    continue
                r = c.BoundingRectangle
                if r.width() <= 0 or r.height() <= 0:
                    continue
                out.append(Element(c.Name or "", role, (r.left, r.top, r.width(), r.height()),
                                   bool(c.IsEnabled), c))
        except Exception:
            pass
        return out

    def invoke(self, el):
        c, P = el.handle, getattr(self.auto, "PatternId", None)
        if c is None or P is None:
            return False
        for pid, method in ((P.InvokePattern, "Invoke"), (P.TogglePattern, "Toggle"),
                            (P.SelectionItemPattern, "Select"),
                            (P.ExpandCollapsePattern, "Expand"),
                            (P.LegacyIAccessiblePattern, "DoDefaultAction")):
            try:
                pat = c.GetPattern(pid)
                if pat:
                    getattr(pat, method)()
                    return True
            except Exception:
                continue
        return False

    def set_text(self, el, text):
        try:
            pat = el.handle.GetPattern(self.auto.PatternId.ValuePattern)
            if pat:
                pat.SetValue(text)
                return True
        except Exception:
            pass
        return False

    def element_at(self, x, y):
        if not self.auto:
            return None
        try:
            c = self.auto.ControlFromPoint(x, y)
            r = c.BoundingRectangle
            return Element(c.Name or "", (c.ControlTypeName or "").replace("Control", "").lower(),
                           (r.left, r.top, r.width(), r.height()), bool(c.IsEnabled), c)
        except Exception:
            return None

    def _focus_hwnd(self):
        class GUITHREADINFO(self.ct.Structure):
            _fields_ = [("cbSize", self.wt.DWORD), ("flags", self.wt.DWORD),
                        ("hwndActive", self.wt.HWND), ("hwndFocus", self.wt.HWND),
                        ("hwndCapture", self.wt.HWND), ("hwndMenuOwner", self.wt.HWND),
                        ("hwndMoveSize", self.wt.HWND), ("hwndCaret", self.wt.HWND),
                        ("rcCaret", self.wt.RECT)]
        info = GUITHREADINFO(cbSize=self.ct.sizeof(GUITHREADINFO))
        if self.user32.GetGUIThreadInfo(0, self.ct.byref(info)):
            return info.hwndFocus or info.hwndActive
        return self.user32.GetForegroundWindow()

    def post_click(self, x, y, double=False, button="left"):
        pt = self.wt.POINT(x, y)
        hwnd = self.user32.WindowFromPoint(pt)
        if not hwnd:
            return False
        self.user32.ScreenToClient(hwnd, self.ct.byref(pt))
        lp = (pt.y << 16) | (pt.x & 0xFFFF)
        down, up, mk = {"left": (0x201, 0x202, 1), "right": (0x204, 0x205, 2),
                        "middle": (0x207, 0x208, 0x10)}.get(button, (0x201, 0x202, 1))
        for _ in range(2 if double else 1):
            self.user32.PostMessageW(hwnd, down, mk, lp)
            self.user32.PostMessageW(hwnd, up, 0, lp)
        return True

    def post_text(self, text):
        hwnd = self._focus_hwnd()
        if not hwnd:
            return False
        for ch in text:
            self.user32.PostMessageW(hwnd, 0x0102, ord(ch), 1)      # WM_CHAR
        return True

    def post_key(self, key):
        vk = VK.get(key.lower())
        hwnd = self._focus_hwnd()
        if vk is None or not hwnd:
            return False
        self.user32.PostMessageW(hwnd, 0x0100, vk, 1)                # WM_KEYDOWN
        self.user32.PostMessageW(hwnd, 0x0101, vk, 0xC0000001)       # WM_KEYUP
        return True

    def window_rect(self, title_part):
        found = []

        @self.ct.WINFUNCTYPE(self.wt.BOOL, self.wt.HWND, self.wt.LPARAM)
        def cb(h, _):
            if self.user32.IsWindowVisible(h):
                buf = self.ct.create_unicode_buffer(512)
                self.user32.GetWindowTextW(h, buf, 512)
                if title_part.lower() in buf.value.lower():
                    found.append(h)
                    return False
            return True
        self.user32.EnumWindows(cb, 0)
        if not found:
            return None
        r = self.wt.RECT()
        self.user32.GetWindowRect(found[0], self.ct.byref(r))
        front = self.user32.GetForegroundWindow() == found[0]
        return (r.left, r.top, r.right - r.left, r.bottom - r.top), front


def make_backend(platform: str = sys.platform) -> A11yBackend:
    if platform.startswith("win"):
        try:
            return WindowsBackend()
        except Exception:
            pass
    return A11yBackend()


# ── executors ────────────────────────────────────────────────────────────

COMBO_RE = re.compile(r"\b(ctrl|control|alt|win|cmd|super|shift)\b", re.I)


class A11yExecutor:
    """Adds click_element / set_text, and Background mode, on top of any executor."""

    def __init__(self, inner: Any, backend: A11yBackend, background: bool = False,
                 dry_run: bool = False):
        self.inner, self.backend = inner, backend
        self.background, self.dry_run = background, dry_run

    def _find(self, action: Action) -> Element:
        name = str(action.params.get("name", "")).strip()
        el = find(self.backend.elements(), name, action.params.get("role"))
        if el is None:
            raise RuntimeError(f"no element named {name!r} in the app in front; "
                               f"use screen coordinates instead")
        return el

    def __getattr__(self, name):         # window_title etc. from the wrapped executor
        return getattr(self.inner, name)

    async def execute(self, action: Action) -> Any:
        import asyncio
        k = action.kind
        if k in (ActionKind.CLICK_ELEMENT, ActionKind.SET_TEXT):
            el = await asyncio.to_thread(self._find, action) if action.params.get("name") else None
            if self.dry_run:
                return {"dry_run": True, "kind": k.value, "element": el.name if el else None}
            if k == ActionKind.SET_TEXT:
                text = str(action.params.get("text", ""))
                if el is not None and await asyncio.to_thread(self.backend.set_text, el, text):
                    return {"background": True, "set_text": el.name}
                if el is not None and not self.background:
                    x, y = el.center
                    await self.inner.execute(Action(ActionKind.CLICK, {"x": x, "y": y}))
                return await self.execute(Action(ActionKind.TYPE, {"text": text}))
            if await asyncio.to_thread(self.backend.invoke, el):
                return {"background": True, "pressed": el.name}
            if self.background:
                if await asyncio.to_thread(self.backend.post_click, *el.center):
                    return {"background": True, "posted_click": el.name}
                raise RuntimeError(f"can't press {el.name!r} without the mouse")
            x, y = el.center
            action.params.update(x=x, y=y)      # so the loop's override check knows
            return await self.inner.execute(Action(ActionKind.CLICK, {"x": x, "y": y}))
        if not self.background or self.dry_run:
            return await self.inner.execute(action)
        # Background mode: never move the real pointer.
        p = action.params
        if k in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK):
            x, y = int(p.get("x", 0)), int(p.get("y", 0))
            el = await asyncio.to_thread(self.backend.element_at, x, y)
            if k == ActionKind.CLICK and el is not None and el.role in INTERACTIVE - {"edit", "document"} \
                    and await asyncio.to_thread(self.backend.invoke, el):
                return {"background": True, "pressed": el.name}
            if await asyncio.to_thread(self.backend.post_click, x, y,
                                       k == ActionKind.DOUBLE_CLICK, p.get("button", "left")):
                return {"background": True, "posted_click": [x, y]}
            raise RuntimeError("background click failed; turn off --background for this app")
        if k == ActionKind.TYPE:
            if await asyncio.to_thread(self.backend.post_text, str(p.get("text", ""))):
                return {"background": True, "typed": len(str(p.get("text", "")))}
            raise RuntimeError("background typing failed; turn off --background for this app")
        if k == ActionKind.KEY:
            key = str(p.get("key", ""))
            if COMBO_RE.search(key) or "+" in key:
                raise RuntimeError(f"{key!r} needs the real keyboard; Background mode only sends "
                                   f"simple keys (enter, tab, esc, arrows…). Use click_element "
                                   f"or the app's menu instead")
            if await asyncio.to_thread(self.backend.post_key, key):
                return {"background": True, "key": key}
            raise RuntimeError(f"background key {key!r} failed")
        if k in (ActionKind.DRAG, ActionKind.MOVE, ActionKind.SCROLL):
            raise RuntimeError(f"{k.value} needs the real mouse; not available in Background mode")
        return await self.inner.execute(action)


class PrivateWindow:
    """Private mode: where the chosen app's window is, and whether it's in front."""

    def __init__(self, title_part: str, locate: Optional[Callable[[str], Optional[Tuple[Rect, bool]]]] = None):
        self.title_part = title_part
        self._locate = locate or make_backend().window_rect
        self.rect: Optional[Rect] = None
        self.front = False

    def region(self) -> Optional[Rect]:
        """The window's rect when it's visible in front, else None (blank frame)."""
        got = self._locate(self.title_part)
        if not got:
            self.rect, self.front = None, False
            return None
        self.rect, self.front = got
        return self.rect if self.front else None


SWITCH_RE = re.compile(r"^(alt\+tab|alt\+esc|win|win\+\w+|ctrl\+esc|cmd\+tab|super)$", re.I)


class PrivateExecutor:
    """Private mode: coordinates are relative to the app's window; stay inside it."""

    def __init__(self, inner: Any, window: PrivateWindow):
        self.inner, self.window = inner, window

    def __getattr__(self, name):         # window_title etc. from the wrapped executor
        return getattr(self.inner, name)

    async def execute(self, action: Action) -> Any:
        k, p = action.kind, action.params
        if k == ActionKind.LAUNCH:
            raise RuntimeError(f"Private mode: stays in '{self.window.title_part}' (no launching)")
        if k == ActionKind.KEY and SWITCH_RE.match(str(p.get("key", "")).replace(" ", "")):
            raise RuntimeError(f"Private mode: stays in '{self.window.title_part}' (no app switching)")
        if any(c in p for c in ("x", "to_x")):
            r = self.window.rect
            if r is None or not self.window.front:
                raise RuntimeError(f"'{self.window.title_part}' is not in front")
            for kx, ky in (("x", "y"), ("to_x", "to_y")):
                if kx in p and ky in p:
                    x, y = int(p[kx]), int(p[ky])
                    if not (0 <= x < r[2] and 0 <= y < r[3]):
                        raise RuntimeError("Private mode: that point is outside the app's window")
                    p[kx], p[ky] = x + r[0], y + r[1]      # to screen coordinates
        return await self.inner.execute(action)
