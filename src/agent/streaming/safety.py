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
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple  # noqa: F401

from .events import Action, ActionKind, INPUT_KINDS

# A confirm callback receives the action and the reason, returns approve?
ConfirmFn = Callable[[Action, str], Awaitable[bool]]
CursorReader = Callable[[], Optional[Tuple[int, int]]]

SENSITIVE_WORDS = re.compile(
    r"\b(send|submit|pay|payment|purchase|buy|checkout|order|delete|remove|"
    r"publish|post|transfer|wire|confirm|sign|unsubscribe|format|"
    r"download|install|allow notifications)\b", re.I)
SENSITIVE_KEYS = {"enter", "return"}  # often the "submit" of a form

# Windows where every input needs a yes: password managers, banking, wallets,
# system security settings, remote admin.
SENSITIVE_WINDOWS = re.compile(
    r"(password|passwort|1password|bitwarden|lastpass|keepass|dashlane|keychain|"
    r"credential manager|\bbank|banking|paypal|stripe dashboard|wallet|metamask|coinbase|"
    r"binance|windows security|user account control|bitlocker|registry editor|regedit|"
    r"group policy|firewall|anydesk|teamviewer|sign.?in to|log.?in to|2fa|authenticator)",
    re.I)

# Download, installer and file dialogs: an ad or fake button may have opened one.
# Browser windows are excluded: their titles are web page titles ("How to setup...").
DOWNLOAD_WINDOWS = re.compile(
    r"^(save as|save file|open|open file|downloads?|file download.*)$|"
    r"\bsetup\b|\binstall(?:er|ing|ation)?\b|\.(?:exe|msi|apk|dmg|bat|scr)\b", re.I)
BROWSER_TITLE = re.compile(r"(google chrome|microsoft.? edge|firefox|brave|opera|vivaldi|safari)\s*$",
                           re.I)


# Keys that move focus away from the current window: always allowed.
SWITCH_KEYS = {"alt+tab", "win", "ctrl+esc", "alt+esc", "win+tab", "win+d"}

CLOSE_KEYS = {"esc", "escape", "ctrl+w", "alt+f4", "alt+left", "browserback"}


def _is_close_key(action: Action) -> bool:
    """Closing or going back is always allowed: it is how unwanted things get cut."""
    return action.kind == ActionKind.KEY and \
        str(action.params.get("key", "")).lower().replace(" ", "") in CLOSE_KEYS


def is_download_window(title: str) -> bool:
    t = (title or "").strip()
    return bool(t) and not BROWSER_TITLE.search(t) and bool(DOWNLOAD_WINDOWS.search(t))


_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "a private key"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,})"), "an API key"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "an AWS access key"),
    (re.compile(r"\b(ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}"), "a GitHub token"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "a Slack token"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "a Google API key"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "a login token"),
]


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def find_secret(text: str) -> Optional[str]:
    """Name the kind of secret in ``text`` if it looks like one, else None."""
    for pat, what in _SECRET_PATTERNS:
        if pat.search(text):
            return what
    for m in re.finditer(r"(?:\d[ -]?){13,19}", text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return "a payment card number"
    for tok in re.findall(r"[A-Za-z0-9+/_=-]{32,}", text):
        kinds = sum(bool(re.search(p, tok)) for p in (r"[a-z]", r"[A-Z]", r"\d"))
        if kinds == 3:
            return "a long random secret"
    return None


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
    ActionKind.CLICK_ELEMENT: "click",
    ActionKind.SET_TEXT: "type_text",
}


class SafetyGate:
    def __init__(self, kernel: Any = None, tool_name: str = "desktop_control",
                 extra_sensitive: Optional[re.Pattern] = None,
                 window_title: Optional[Callable[[], Optional[str]]] = None,
                 sensitive_windows: Optional[re.Pattern] = SENSITIVE_WINDOWS,
                 blocked_windows: Optional[re.Pattern] = None,
                 own_terminal: Any = None):
        self.kernel = kernel
        # The agent's own control terminal (ownwindow.OwnTerminal): never typed
        # or clicked in, or the agent would talk to (and answer) itself.
        self.own_terminal = own_terminal
        self.tool_name = tool_name
        self.extra_sensitive = extra_sensitive
        # window_title() -> title of the focused window, if the platform can tell
        self.window_title = window_title
        self.sensitive_windows = sensitive_windows
        self.blocked_windows = blocked_windows

    def is_sensitive(self, action: Action, instruction: str = "") -> Optional[str]:
        if action.sensitive:
            return "policy marked this action as sensitive"
        if action.kind in (ActionKind.TYPE, ActionKind.SET_TEXT):
            secret = find_secret(str(action.params.get("text", "")))
            if secret:
                return f"about to type what looks like {secret}"
        title = self._title()
        if title and self.sensitive_windows and self.sensitive_windows.search(title):
            return f"sensitive window in focus: {title[:60]!r}"
        if title and is_download_window(title) and not _is_close_key(action):
            return f"download/installer window in focus: {title[:60]!r}"
        text = " ".join(str(v) for v in action.params.values())
        if action.kind in (ActionKind.TYPE, ActionKind.SET_TEXT) and \
                SENSITIVE_WORDS.search(action.rationale or ""):
            return f"typing for a sensitive step: {action.rationale}"
        if action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.KEY,
                           ActionKind.CLICK_ELEMENT):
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

    def _own_terminal_hit(self, action: Action) -> Optional[str]:
        t = self.own_terminal
        if t is None:
            return None
        why = ("that is the agent's own control terminal, where the user talks to it; "
               "switch to the app you need first (launch it, alt+tab, or its taskbar icon)")
        try:
            if action.kind in (ActionKind.TYPE, ActionKind.KEY, ActionKind.SET_TEXT):
                key = str(action.params.get("key", "")).lower().replace(" ", "")
                if action.kind == ActionKind.KEY and key in SWITCH_KEYS:
                    return None
                return why if t.focused() else None
            if action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.DRAG):
                p = action.params
                pts = [(p.get("x", 0), p.get("y", 0))]
                if action.kind == ActionKind.DRAG:
                    pts.append((p.get("to_x", 0), p.get("to_y", 0)))
                return why if any(t.contains(float(x), float(y)) for x, y in pts) else None
        except Exception:
            return None
        return None

    def _title(self) -> Optional[str]:
        if not self.window_title:
            return None
        try:
            return self.window_title()
        except Exception:
            return None

    async def check(self, action: Action, instruction: str = "") -> GateDecision:
        if action.kind not in INPUT_KINDS:
            return GateDecision(True, reason="non-input action")
        own = self._own_terminal_hit(action)
        if own:
            return GateDecision(False, reason=own, verdict="block")
        title = self._title()
        if title and self.blocked_windows and self.blocked_windows.search(title):
            return GateDecision(False, reason=f"agent may not act in {title[:60]!r}",
                                verdict="block")

        if self.kernel is not None:
            command = KERNEL_COMMAND[action.kind]
            params: Dict[str, Any] = dict(action.params)
            scan = str(params.get("text", "")) if action.kind in (ActionKind.TYPE,
                                                                  ActionKind.SET_TEXT) else ""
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
