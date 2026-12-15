"""The agent's helpers that touch no mouse or keyboard: asking, learning, files.

``ask_user``        ask you something only you know. The answer is remembered
                    (unless it looks secret), so the same question is never
                    asked twice.
``ask_ai``          ask an AI advisor a how-to question as plain text. Text is
                    far cheaper than screenshots, so the agent researches first
                    instead of learning by trial and error. Answers are kept as
                    lessons and reused for free next time. Only the question is
                    sent: never your resume or personal facts.
``remember``        save a lesson the agent worked out itself.
``prepare_resume``  copy your resume to a new file for one job and open it
                    (in Word for .docx). The original is never changed.
``log_application`` add a job to the applications tracker.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Any, Awaitable, Callable, Optional, Tuple

from .events import Action, ActionKind
from .knowledge import Knowledge
from .safety import find_secret

AskFn = Callable[[str], Awaitable[str]]
CompleteFn = Callable[[str, str, Optional[bytes]], Awaitable[str]]

ASSIST_KINDS = {ActionKind.ASK_USER, ActionKind.ASK_AI, ActionKind.REMEMBER,
                ActionKind.PREPARE_RESUME, ActionKind.LOG_APPLICATION}

SECRET_QUESTION = re.compile(r"pass ?word|passcode|\botp\b|one.?time|verification code|"
                             r"\bpin\b|cvv|card number|security code|2fa|secret", re.I)

ADVISOR_SYSTEM = """You advise an AI agent that operates a Windows PC (mouse, keyboard,
screenshots) for its user. Answer its question with practical, specific steps:
which site or page, what to click or type, common traps (ads, pop-ups, fake
buttons, sign-up walls) and how to avoid them. Under 150 words. No preamble.
Never invent facts about the user; say "ask the user" for anything personal.
Only recommend legitimate sites and honest actions."""


def open_file(path: str) -> None:
    """Open with the default app (.docx -> Word)."""
    if sys.platform == "win32":
        os.startfile(path)                                   # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)


class Assistant:
    def __init__(self, knowledge: Knowledge, ask_user: Optional[AskFn] = None,
                 advisor: Optional[CompleteFn] = None, dry_run: bool = True,
                 opener: Callable[[str], None] = open_file):
        self.knowledge = knowledge
        self.ask_user_fn = ask_user
        self.advisor = advisor
        self.dry_run = dry_run
        self.opener = opener
        self.stats = {"asked_user": 0, "asked_ai": 0, "reused": 0}

    def context(self, instruction: str) -> str:
        return self.knowledge.context(instruction)

    async def handle(self, action: Action) -> Tuple[bool, str, Optional[Tuple[str, str]]]:
        """Run one helper action -> (ok, detail, (question, answer) to show the model)."""
        p = action.params or {}
        k = action.kind
        if k == ActionKind.ASK_USER:
            return await self._ask_user(str(p.get("question", "")).strip())
        if k == ActionKind.ASK_AI:
            return await self._ask_ai(str(p.get("question", "")).strip())
        if k == ActionKind.REMEMBER:
            key, value = str(p.get("key", "")), str(p.get("value", ""))
            if find_secret(value) or SECRET_QUESTION.search(key):
                return False, "not saved: looks like a secret", None
            if self.dry_run:
                return True, "dry run: not saved", None
            self.knowledge.remember(key, value, source="agent")
            return True, f"remembered: {key[:60]}", None
        if k == ActionKind.PREPARE_RESUME:
            name = str(p.get("name", "")) or "tailored resume"
            if self.dry_run:
                return True, f"dry run: would copy your resume to '{name}' and open it", None
            try:
                path = self.knowledge.prepare_resume(name)
            except FileNotFoundError as e:
                return False, str(e), None
            try:
                self.opener(path)
            except Exception as e:
                return False, f"copied to {path} but could not open it: {e}", None
            return True, f"copied and opened: {path}", ("resume copy", path)
        if k == ActionKind.LOG_APPLICATION:
            if self.dry_run:
                return True, "dry run: not logged", None
            msg = self.knowledge.log_application(
                str(p.get("company", "")), str(p.get("role", "")), str(p.get("url", "")),
                str(p.get("status", "applied")), str(p.get("resume", "")),
                str(p.get("notes", "")))
            return True, msg, None
        return False, f"unknown helper {k.value}", None

    async def _ask_user(self, q: str):
        if not q:
            return False, "empty question", None
        secret = bool(SECRET_QUESTION.search(q))
        if not secret:
            known = self.knowledge.recall(q)
            if known is not None:
                self.stats["reused"] += 1
                return True, "already known (not asked again)", (q, known)
        if self.ask_user_fn is None:
            return False, "nobody to ask", None
        self.stats["asked_user"] += 1
        answer = (await self.ask_user_fn(q)).strip()
        if not answer:
            return True, "no answer from the user", (q, "(no answer)")
        if secret or find_secret(answer):
            # Never stored, never shown to the model.
            return True, "user answered (kept private)", (q, "(the user handled it privately)")
        self.knowledge.remember(q, answer, source="user", kind="fact")
        return True, "answered and remembered", (q, answer)

    async def _ask_ai(self, q: str):
        if not q:
            return False, "empty question", None
        known = self.knowledge.recall(q, kind="lesson")
        if known is not None:
            self.stats["reused"] += 1
            return True, "learned before (no new AI call)", (q, known)
        if self.advisor is None:
            return False, "no advisor model configured", None
        self.stats["asked_ai"] += 1
        answer = (await self.advisor(ADVISOR_SYSTEM, q, None)).strip()[:1500]
        if answer:
            self.knowledge.remember(q, answer, source="advisor")
        return True, "advisor answered (saved as a lesson)", (q, answer or "(no answer)")
