"""Executors turn approved actions into real (or recorded) input events."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from .events import Action, ActionKind


class ActionExecutor:
    async def execute(self, action: Action) -> Any:
        raise NotImplementedError

    def cursor_position(self) -> Optional[Tuple[int, int]]:
        return None


class DryRunExecutor(ActionExecutor):
    """Records actions instead of performing them. Safe default."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.performed: List[Action] = []
        self._cursor: Optional[Tuple[int, int]] = None

    async def execute(self, action: Action) -> Any:
        if self.delay:
            await asyncio.sleep(self.delay)
        self.performed.append(action)
        if action.kind in (ActionKind.CLICK, ActionKind.MOVE):
            self._cursor = (int(action.params.get("x", 0)), int(action.params.get("y", 0)))
        return {"dry_run": True, "kind": action.kind.value, "params": action.params}

    def cursor_position(self) -> Optional[Tuple[int, int]]:
        return self._cursor


class DesktopExecutor(ActionExecutor):
    """Drives the real mouse/keyboard through the repo's ``DesktopToolV2``.

    pyautogui's FAILSAFE stays on: slamming the mouse into a screen corner
    raises and stops the agent, in addition to the loop's own override check.
    """

    COMMANDS = {
        ActionKind.CLICK: "click",
        ActionKind.TYPE: "type_text",
        ActionKind.KEY: "key_press",
        ActionKind.SCROLL: "scroll",
        ActionKind.MOVE: "move_mouse",
    }

    def __init__(self, tool: Any = None):
        if tool is None:
            from ..tools.desktop_v2 import DesktopToolV2
            tool = DesktopToolV2()
        self.tool = tool

    async def execute(self, action: Action) -> Any:
        cmd = self.COMMANDS.get(action.kind)
        if cmd is None:
            return {"skipped": action.kind.value}
        kwargs: Dict[str, Any] = dict(action.params)
        result = await asyncio.to_thread(self.tool.run, cmd, **kwargs)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])
        return result

    def cursor_position(self) -> Optional[Tuple[int, int]]:
        try:
            pos = self.tool.run("get_mouse_position")
            return int(pos["x"]), int(pos["y"])
        except Exception:
            return None
