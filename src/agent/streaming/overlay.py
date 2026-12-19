"""A live on-screen view of what the agent is doing.

Two always-on-top windows, drawn with tkinter (part of Python on Windows):

* a small status panel in the bottom-right corner: the task, the step it is
  doing right now and why, and what is waiting for you;
* a red ring at the point it is about to click, shown a moment before the
  click (``StreamingAgentLoop(preview_delay=...)``) and removed afterwards.

Neither can be clicked or take keyboard focus: on Windows they are made
click-through and no-activate, so the agent's clicks and keys go to the app
under them. On Windows 10 2004+ they are also excluded from screen capture,
so the model never sees them; elsewhere the prompt tells it to ignore them.

All tkinter calls run on one background thread; other threads only put
messages on a queue.
"""
from __future__ import annotations

import queue
import sys
import threading
from typing import Any, Dict, Optional, Tuple

POINTER_KINDS = ("click", "double_click", "drag", "move", "annotate")

PROMPT_NOTE = ("A small dark 'Software Brain' status panel (bottom-right) and a red ring may "
               "appear on screen: they are YOUR OWN live display for the user. Ignore them "
               "and never click them.")


def _short(v: Any, n: int = 60) -> str:
    s = str(v)
    return s if len(s) <= n else s[:n - 1] + "…"


def describe(kind: str, params: Dict[str, Any]) -> str:
    """One readable line for an action, e.g. 'Click at (640, 80)'."""
    p = params or {}
    if kind == "annotate":
        return f"Look here: {p.get('label') or 'this'}"
    if kind in ("click", "double_click", "move"):
        word = {"click": "Click", "double_click": "Double-click", "move": "Move mouse"}[kind]
        btn = p.get("button")
        extra = f" ({btn})" if btn and btn != "left" else ""
        return f"{word}{extra} at ({p.get('x')}, {p.get('y')})"
    if kind == "drag":
        return f"Drag ({p.get('x')}, {p.get('y')}) → ({p.get('to_x')}, {p.get('to_y')})"
    if kind == "click_element":
        return f"Press '{_short(p.get('name', ''), 40)}'"
    if kind == "set_text":
        return f"Fill '{_short(p.get('name', ''), 30)}' with \"{_short(p.get('text', ''), 30)}\""
    if kind == "type":
        return f'Type "{_short(p.get("text", ""), 50)}"'
    if kind == "key":
        return f"Press {p.get('key')}"
    if kind == "scroll":
        return f"Scroll {p.get('direction', 'down')} {p.get('amount', '')}".rstrip()
    if kind == "launch":
        return f"Open {p.get('name')}"
    if kind == "wait":
        return f"Wait {p.get('seconds', '')} s"
    if kind == "zoom":
        return "Look closer at a region"
    if kind == "note":
        return f"Note: {_short(p.get('text', ''), 60)}"
    if kind == "escalate":
        return "Hand over to the stronger model"
    if kind == "ask_user":
        return f"Asking you: {_short(p.get('question', ''), 60)}"
    if kind == "ask_ai":
        return f"Researching: {_short(p.get('question', ''), 60)}"
    if kind == "remember":
        return f"Learning: {_short(p.get('key', ''), 60)}"
    if kind == "prepare_resume":
        return f"Copying your resume for {_short(p.get('name', ''), 50)}"
    if kind == "log_application":
        return f"Logging application: {p.get('company', '')} - {p.get('role', '')}"
    return kind


def target_point(kind: str, params: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    if kind not in POINTER_KINDS:
        return None
    try:
        if kind == "annotate":      # point at the middle of the highlighted box
            return (int(params["x"]) + int(params.get("w", 0)) // 2,
                    int(params["y"]) + int(params.get("h", 0)) // 2)
        return int(params["x"]), int(params["y"])
    except (KeyError, TypeError, ValueError):
        return None


def view_for_event(type_: str, d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What the overlay should show for a loop event (None = no change).

    Returns a dict with any of: task, step, why, state ("working" | "waiting" |
    "paused" | "done" | "failed"), mark ((x, y) or None to clear).
    """
    if type_ == "instruction":
        text = d.get("text") or d.get("instruction")
        return {"task": text, "step": "Thinking…", "why": "", "state": "working",
                "mark": None} if text else None
    if type_ == "action_started":
        kind = d.get("kind", "")
        if kind == "done":
            return None
        return {"step": describe(kind, d.get("params", {})), "why": d.get("rationale", ""),
                "state": "working", "mark": target_point(kind, d.get("params", {}))}
    if type_ == "action_result":
        st = d.get("status")
        if st in ("blocked", "declined", "failed"):
            return {"step": f"{st.capitalize()}: {describe(d.get('kind', ''), d.get('params', {}))}",
                    "why": _short(d.get("detail", ""), 90), "state": "failed", "mark": None}
        return {"mark": None}
    if type_ == "confirm_required":
        return {"step": f"Waiting for your yes: {describe(d.get('kind', ''), d.get('params', {}))}",
                "why": "Answer y or n in the terminal", "state": "waiting",
                "mark": target_point(d.get("kind", ""), d.get("params", {}))}
    if type_ == "human_override":
        return {"step": "Paused: you moved the mouse", "why": "Type /resume to continue",
                "state": "paused", "mark": None}
    if type_ == "paused":
        return {"step": "Paused", "why": str(d.get("reason", "")), "state": "paused", "mark": None}
    if type_ == "resumed":
        return {"step": "Resumed", "why": "", "state": "working"}
    if type_ == "turn_done":
        ok = d.get("success", True)
        return {"step": "Done" if ok else "Stopped", "why": _short(d.get("summary", ""), 140),
                "state": "done" if ok else "failed", "mark": None}
    if type_ == "error" and d.get("fatal"):
        return {"step": "Stopped: model error", "why": _short(d.get("error", ""), 140),
                "state": "failed", "mark": None}
    return None


STATE_COLORS = {"working": "#4ea1ff", "waiting": "#ffb020", "paused": "#ffb020",
                "done": "#3ccf6e", "failed": "#ff5a5a", "idle": "#9aa0a6"}


class Overlay:
    PANEL_W, PANEL_H = 400, 118
    RING = 46

    def __init__(self, exclude_from_capture: bool = True):
        self.exclude_from_capture = exclude_from_capture
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._ready = threading.Event()
        self._ok = False
        self._thread: Optional[threading.Thread] = None

    # ── public, thread-safe ──

    def start(self, timeout: float = 5.0) -> bool:
        """Open the windows. Returns False (and the agent runs without them)
        if tkinter or a display is not available."""
        self._thread = threading.Thread(target=self._run, name="overlay", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)
        return self._ok

    def show(self, **view: Any) -> None:
        if self._ok:
            self._q.put(view)

    def on_event(self, ev: Any) -> None:
        v = view_for_event(ev.type.value, ev.data)
        if v:
            self.show(**v)

    def close(self) -> None:
        if self._ok:
            self._q.put({"_quit": True})

    # ── tkinter thread ──

    def _run(self) -> None:
        try:
            import tkinter as tk
            self._tk = tk
            root = tk.Tk()
        except Exception:
            self._ready.set()
            return
        self.root = root
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        x, y = sw - self.PANEL_W - 16, sh - self.PANEL_H - 72     # above the taskbar
        root.overrideredirect(True)
        root.geometry(f"{self.PANEL_W}x{self.PANEL_H}+{x}+{y}")
        root.configure(bg="#16181d")
        self._topmost(root, alpha=0.9)
        self.bar = tk.Frame(root, bg=STATE_COLORS["idle"], width=6)
        self.bar.pack(side="left", fill="y")
        body = tk.Frame(root, bg="#16181d")
        body.pack(side="left", fill="both", expand=True, padx=10, pady=6)
        font = ("Segoe UI", 10) if sys.platform == "win32" else ("DejaVu Sans", 10)
        self.title = tk.Label(body, text="Software Brain · watching", fg="#9aa0a6", bg="#16181d",
                              font=(font[0], 8), anchor="w")
        self.task = tk.Label(body, text="Type what you want done in the terminal", fg="#e8eaed",
                             bg="#16181d", font=(font[0], 9), anchor="w", justify="left",
                             wraplength=self.PANEL_W - 30)
        self.step = tk.Label(body, text="", fg="#ffffff", bg="#16181d",
                             font=(font[0], 11, "bold"), anchor="w", justify="left",
                             wraplength=self.PANEL_W - 30)
        self.why = tk.Label(body, text="Move the mouse to stop it", fg="#bdc1c6", bg="#16181d",
                            font=(font[0], 9), anchor="w", justify="left",
                            wraplength=self.PANEL_W - 30)
        for w in (self.title, self.task, self.step, self.why):
            w.pack(fill="x", anchor="w")

        # Red ring where the agent is about to click.
        # Windows makes this colour see-through; elsewhere use a plain background.
        key = "#ff00fe" if sys.platform == "win32" else "#16181d"
        ring = tk.Toplevel(root)
        ring.overrideredirect(True)
        ring.configure(bg=key)
        c = tk.Canvas(ring, width=self.RING, height=self.RING, bg=key, highlightthickness=0)
        c.pack()
        c.create_oval(3, 3, self.RING - 3, self.RING - 3, outline="#ff2d2d", width=4)
        c.create_oval(self.RING / 2 - 3, self.RING / 2 - 3, self.RING / 2 + 3,
                      self.RING / 2 + 3, fill="#ff2d2d", outline="")
        if sys.platform == "win32":
            try:
                ring.attributes("-transparentcolor", key)
            except Exception:
                pass
        self._topmost(ring, alpha=0.95)
        ring.withdraw()
        self.ring = ring

        self._ok = True
        self._ready.set()
        root.after(30, self._pump)
        try:
            root.mainloop()
        finally:
            self._ok = False

    def _topmost(self, w: Any, alpha: float) -> None:
        w.attributes("-topmost", True)
        try:
            w.attributes("-alpha", alpha)
        except Exception:
            pass
        if sys.platform == "win32":
            w.update_idletasks()
            self._win32_passive(w)

    def _win32_passive(self, w: Any) -> None:
        """Click-through, never focused, no taskbar button, hidden from capture."""
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(w.winfo_id()) or w.winfo_id()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x80000, 0x20
            WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80, 0x08000000
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT
                                  | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
            if self.exclude_from_capture:
                WDA_EXCLUDEFROMCAPTURE = 0x11
                user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

    def _pump(self) -> None:
        try:
            while True:
                v = self._q.get_nowait()
                if v.get("_quit"):
                    self.root.destroy()
                    return
                self._apply(v)
        except queue.Empty:
            pass
        self.root.after(30, self._pump)

    def _apply(self, v: Dict[str, Any]) -> None:
        if v.get("task") is not None:
            self.task.configure(text=f"Task: {_short(v['task'], 110)}")
        if v.get("step") is not None:
            self.step.configure(text=v["step"])
        if v.get("why") is not None:
            self.why.configure(text=v["why"] or "Move the mouse to stop it")
        if v.get("state"):
            self.bar.configure(bg=STATE_COLORS.get(v["state"], STATE_COLORS["idle"]))
            self.title.configure(text=f"Software Brain · {v['state']}")
        if "mark" in v:
            m = v["mark"]
            if m is None:
                self.ring.withdraw()
            else:
                r = self.RING // 2
                self.ring.geometry(f"{self.RING}x{self.RING}+{int(m[0]) - r}+{int(m[1]) - r}")
                self.ring.deiconify()
                self.ring.lift()
                if sys.platform == "win32":
                    self._win32_passive(self.ring)
