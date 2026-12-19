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
        if action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.MOVE):
            self._cursor = (int(action.params.get("x", 0)), int(action.params.get("y", 0)))
        elif action.kind == ActionKind.DRAG:
            self._cursor = (int(action.params.get("to_x", 0)), int(action.params.get("to_y", 0)))
        return {"dry_run": True, "kind": action.kind.value, "params": action.params}

    def cursor_position(self) -> Optional[Tuple[int, int]]:
        return self._cursor


class GuideExecutor(DryRunExecutor):
    """Guide mode: the agent shows and explains, and never touches input."""

    async def execute(self, action: Action) -> Any:
        out = await super().execute(action)
        out["guide"] = True
        return out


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
        ActionKind.LAUNCH: "launch_app",
    }

    def __init__(self, tool: Any = None):
        if tool is None:
            from ..tools.desktop_v2 import DesktopToolV2
            tool = DesktopToolV2()
        self.tool = tool

    async def execute(self, action: Action) -> Any:
        if action.kind == ActionKind.TYPE and not str(action.params.get("text", "")).isascii():
            return await asyncio.to_thread(self._paste, str(action.params.get("text", "")))
        if action.kind in (ActionKind.DOUBLE_CLICK, ActionKind.DRAG):
            return await asyncio.to_thread(self._pointer, action)
        cmd = self.COMMANDS.get(action.kind)
        if cmd is None:
            return {"skipped": action.kind.value}
        kwargs: Dict[str, Any] = dict(action.params)
        result = await asyncio.to_thread(self.tool.run, cmd, **kwargs)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])
        return result

    @staticmethod
    def _paste(text: str) -> Any:
        """pyautogui can only type ASCII; paste anything else via the clipboard."""
        try:
            import pyperclip  # type: ignore
        except ImportError as e:
            raise RuntimeError("typing non-ASCII text needs: pip install pyperclip") from e
        import pyautogui  # type: ignore
        old = None
        try:
            old = pyperclip.paste()
        except Exception:
            pass
        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "v")
        if old is not None:
            try:
                pyperclip.copy(old)
            except Exception:
                pass
        return {"success": True, "pasted": len(text)}

    @staticmethod
    def _pointer(action: Action) -> Any:
        import pyautogui  # type: ignore  (FAILSAFE is enabled by desktop_v2)
        p = action.params
        x, y = int(p.get("x", 0)), int(p.get("y", 0))
        if action.kind == ActionKind.DOUBLE_CLICK:
            pyautogui.doubleClick(x, y)
            return {"success": True, "double_clicked": {"x": x, "y": y}}
        tx, ty = int(p.get("to_x", x)), int(p.get("to_y", y))
        pyautogui.moveTo(x, y)
        pyautogui.dragTo(tx, ty, duration=0.4, button=p.get("button", "left"))
        return {"success": True, "dragged": {"from": [x, y], "to": [tx, ty]}}

    def window_title(self) -> Optional[str]:
        try:
            info = self.tool.run("get_focused_window")
            return info.get("title") if isinstance(info, dict) else None
        except Exception:
            return None

    def cursor_position(self) -> Optional[Tuple[int, int]]:
        try:
            pos = self.tool.run("get_mouse_position")
            return int(pos["x"]), int(pos["y"])
        except Exception:
            return None
