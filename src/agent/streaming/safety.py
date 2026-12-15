"""
Runtime safety for the streaming loop.

Three layers, checked for every input action before it touches the machine:

1. Human override: if the real cursor is somewhere the agent did not put it,
   the person has grabbed the mouse. The loop pauses and drops queued actions.
2. Confirmation pause: actions that send, submit, pay, delete or publish (or
   that the policy flagged) wait for an explicit yes. Perception keeps running
   while the loop waits; only the action stage is held.
3. SecurityKernel: the repo's existing pipeline (sandbox, rate limit, injection
   scan of typed text, impact, reversibility, authority policy). BLOCK always
   wins; ASK_USER goes through the kernel's operator approval queue.
"""
from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from .events import Action, ActionKind, INPUT_KINDS

# A confirm callback receives the action and the reason, returns approve?
ConfirmFn = Callable[[Action, str], Awaitable[bool]]
CursorReader = Callable[[], Optional[Tuple[int, int]]]

SENSITIVE_WORDS = re.compile(
    r"\b(send|submit|pay|payment|purchase|buy|checkout|order|delete|remove|"
    r"publish|post|transfer|wire|confirm|sign|unsubscribe|format)\b", re.I)
SENSITIVE_KEYS = {"enter", "return"}  # often the "submit" of a form


async def deny_all(action: Action, reason: str) -> bool:
    """Default confirmation: nobody is there to say yes, so the answer is no."""
    return False


class HumanOverrideMonitor:
    """Detects the person physically moving the mouse.

    After each agent mouse action we record where the cursor should be. On the
    next check, a cursor more than ``tolerance`` px away means a human moved it.
    """

    def __init__(self, cursor_reader: Optional[CursorReader] = None, tolerance: int = 25):
        self.read = cursor_reader
        self.tolerance = tolerance
        self.expected: Optional[Tuple[int, int]] = None

    def agent_moved_to(self, x: int, y: int) -> None:
        self.expected = (int(x), int(y))

    def sync(self) -> None:
        """Accept wherever the cursor is now as the new baseline."""
        if self.read:
            pos = self.read()
            if pos is not None:
                self.expected = (int(pos[0]), int(pos[1]))

    def human_took_over(self) -> bool:
        if not self.read:
            return False
        pos = self.read()
        if pos is None:
            return False
        if self.expected is None:
            self.expected = (int(pos[0]), int(pos[1]))
            return False
        dx, dy = pos[0] - self.expected[0], pos[1] - self.expected[1]
        return math.hypot(dx, dy) > self.tolerance


@dataclass
class GateDecision:
    allowed: bool
    needs_confirmation: bool = False
    reason: str = ""
    verdict: str = ""


# Map streaming action kinds onto the desktop tool/commands the kernel knows.
KERNEL_COMMAND = {
    ActionKind.CLICK: "click",
    ActionKind.DOUBLE_CLICK: "click",
    ActionKind.DRAG: "drag",
    ActionKind.LAUNCH: "launch_app",
    ActionKind.TYPE: "type_text",
    ActionKind.KEY: "key_press",
    ActionKind.SCROLL: "scroll",
    ActionKind.MOVE: "move_mouse",
}


class SafetyGate:
    def __init__(self, kernel: Any = None, tool_name: str = "desktop_control",
                 extra_sensitive: Optional[re.Pattern] = None):
        self.kernel = kernel
        self.tool_name = tool_name
        self.extra_sensitive = extra_sensitive

    def is_sensitive(self, action: Action, instruction: str = "") -> Optional[str]:
        if action.sensitive:
            return "policy marked this action as sensitive"
        text = " ".join(str(v) for v in action.params.values())
        if action.kind == ActionKind.TYPE and SENSITIVE_WORDS.search(action.rationale or ""):
            return f"typing for a sensitive step: {action.rationale}"
        if action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.KEY):
            target = f"{action.rationale} {action.params.get('label', '')} {text}"
            m = SENSITIVE_WORDS.search(target)
            if m:
                return f"looks like a '{m.group(0).lower()}' action"
            if (action.kind == ActionKind.KEY
                    and str(action.params.get("key", "")).lower() in SENSITIVE_KEYS
                    and SENSITIVE_WORDS.search(instruction or "")):
                return "pressing Enter in a task that sends/submits/pays"
        if self.extra_sensitive and self.extra_sensitive.search(f"{action.rationale} {text}"):
            return "matches configured sensitive pattern"
        return None

    async def check(self, action: Action, instruction: str = "") -> GateDecision:
        if action.kind not in INPUT_KINDS:
            return GateDecision(True, reason="non-input action")

        if self.kernel is not None:
            command = KERNEL_COMMAND[action.kind]
            params: Dict[str, Any] = dict(action.params)
            scan = str(params.get("text", "")) if action.kind == ActionKind.TYPE else ""
            # check_action may block on the operator queue; keep the event loop free.
            result = await asyncio.to_thread(
                self.kernel.check_action, self.tool_name, command, params,
                instruction, scan)
            verdict = getattr(result.verdict, "value", str(result.verdict))
            if verdict in ("block", "freeze", "ask_user"):
                return GateDecision(False, reason=result.reason, verdict=verdict)
            kernel_reason = result.reason
        else:
            verdict, kernel_reason = "allow", "no kernel configured"

        why = self.is_sensitive(action, instruction)
        if why:
            return GateDecision(True, needs_confirmation=True, reason=why, verdict=verdict)
        return GateDecision(True, reason=kernel_reason, verdict=verdict)
