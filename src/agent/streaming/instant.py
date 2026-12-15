"""
Instant commands: simple, unambiguous commands run with no model call at all.

"open notepad", "type hello", "press ctrl+s", "scroll down", "undo"... are
done in milliseconds. Anything else, or anything longer ("open notepad and
write a haiku"), goes to the model. While an instruction is still arriving
and looks like it might be an instant command, the model is not called yet,
so the two never act on the same words.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .events import Action, ActionKind
from .policy import PolicyContext, StreamingPolicy

HOTKEYS: Dict[str, str] = {
    "copy": "ctrl+c", "paste": "ctrl+v", "cut": "ctrl+x", "undo": "ctrl+z",
    "redo": "ctrl+y", "save": "ctrl+s", "select all": "ctrl+a", "find": "ctrl+f",
    "new tab": "ctrl+t", "close tab": "ctrl+w", "reopen tab": "ctrl+shift+t",
    "next tab": "ctrl+tab", "previous tab": "ctrl+shift+tab", "refresh": "f5",
    "reload": "f5", "go back": "alt+left", "back": "alt+left", "go forward": "alt+right",
    "switch window": "alt+tab", "next window": "alt+tab", "show desktop": "win+d",
    "minimize": "win+down", "maximize": "win+up", "zoom in": "ctrl+plus",
    "zoom out": "ctrl+minus", "enter": "enter", "escape": "esc", "tab": "tab",
}
KEY_ALIASES = {"control": "ctrl", "command": "win", "cmd": "win", "windows": "win",
               "return": "enter", "escape": "esc", "plus": "+", "space": "space",
               "page down": "pagedown", "page up": "pageup", "delete": "delete"}
TRIGGERS = ("open", "launch", "start", "type", "press", "hit", "scroll", "click",
            "double click", "right click") + tuple(HOTKEYS)

_FILLER = re.compile(r"^(please |can you |could you |now |then |and )+|[.!?]+$")


def _clean(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip().lower())
    return _FILLER.sub("", t).strip()


def _key(spoken: str) -> str:
    s = spoken.strip().lower()
    for a, b in KEY_ALIASES.items():
        s = re.sub(rf"\b{a}\b", b, s)
    s = re.sub(r"\s*(\+|plus| and )\s*", "+", s)
    return re.sub(r"\s+", "+", s)


class InstantCommands:
    """Turns one short command into actions, or returns None."""

    def __init__(self, apps: Optional[Iterable[str]] = None):
        if apps is None:
            try:
                from ..tools.desktop_v2 import APP_WHITELIST
                apps = APP_WHITELIST.keys()
            except Exception:
                apps = ()
        self.apps = {a.lower() for a in apps}

    def match(self, text: str) -> Optional[List[Action]]:
        t = _clean(text)
        if not t:
            return None
        m = re.fullmatch(r"(?:open|launch|start) (?:the )?([a-z0-9 ]+?)(?: app)?", t)
        if m and m.group(1).replace(" ", "") in self.apps:
            return [Action(ActionKind.LAUNCH, {"name": m.group(1).replace(" ", "")}, "instant")]
        raw = re.sub(r"[.!?]+$", "", text.strip())
        m = (re.fullmatch(r"(?:type|write) \"(.+)\"", raw, re.I)
             or re.fullmatch(r"type (.+)", raw, re.I))
        if m and (raw.endswith('"') or " and " not in m.group(1).lower()):
            return [Action(ActionKind.TYPE, {"text": m.group(1).strip()}, "instant")]
        m = re.fullmatch(r"(?:press|hit) ([a-z0-9+ ]+)", t)
        if m:
            return [Action(ActionKind.KEY, {"key": _key(m.group(1))}, "instant")]
        m = re.fullmatch(r"scroll (up|down)(?: (\d+))?", t)
        if m:
            return [Action(ActionKind.SCROLL, {"direction": m.group(1),
                                               "amount": int(m.group(2) or 5)}, "instant")]
        m = re.fullmatch(r"(double click|right click|click) (?:at )?(\d+)[ ,]+(\d+)", t)
        if m:
            x, y = int(m.group(2)), int(m.group(3))
            if m.group(1) == "double click":
                return [Action(ActionKind.DOUBLE_CLICK, {"x": x, "y": y}, "instant")]
            button = "right" if m.group(1) == "right click" else "left"
            return [Action(ActionKind.CLICK, {"x": x, "y": y, "button": button}, "instant")]
        if t in HOTKEYS:
            return [Action(ActionKind.KEY, {"key": HOTKEYS[t]}, f"instant: {t}")]
        return None

    @staticmethod
    def could_become_instant(partial: str) -> bool:
        t = _clean(partial)
        if not t or " and " in f" {t} ":
            return False
        return any(t == trig or t.startswith(trig + " ") or trig.startswith(t)
                   for trig in TRIGGERS)


class InstantPolicy(StreamingPolicy):
    """Runs instant commands itself and hands everything else to ``fallback``."""

    def __init__(self, fallback: Optional[StreamingPolicy], commands: Optional[InstantCommands] = None):
        self.fallback = fallback
        self.commands = commands or InstantCommands()
        self._handled = False

    async def reset(self) -> None:
        self._handled = False
        if self.fallback:
            await self.fallback.reset()

    def _instant(self, ctx: PolicyContext) -> Tuple[bool, List[Action]]:
        """(handled, actions)."""
        if self._handled:
            return True, []
        if ctx.instruction_final and not ctx.history:
            acts = self.commands.match(ctx.instruction)
            if acts:
                self._handled = True
                return True, acts + [Action(ActionKind.DONE, {"summary": ctx.instruction},
                                            "instant")]
        if not ctx.instruction_final and self.commands.could_become_instant(ctx.instruction):
            return True, []     # wait for the rest before calling a model
        return False, []

    def task_finished(self, instruction, history, success):
        """Pass outcomes on so a learning fallback (TieredPolicy) can learn."""
        if self._handled:
            return None     # done instantly: nothing for the model router to learn
        hook = getattr(self.fallback, "task_finished", None)
        return hook(instruction, history, success) if hook else None

    async def step(self, ctx: PolicyContext) -> List[Action]:
        handled, acts = self._instant(ctx)
        if handled or self.fallback is None:
            return acts
        return await self.fallback.step(ctx)

    async def stream_step(self, ctx: PolicyContext):
        handled, acts = self._instant(ctx)
        if handled or self.fallback is None:
            for a in acts:
                yield a
            return
        if hasattr(self.fallback, "stream_step"):
            async for a in self.fallback.stream_step(ctx):
                yield a
        else:
            for a in await self.fallback.step(ctx):
                yield a
