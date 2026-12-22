"""
thinking.py — let the strong model think, and keep what it worked out.

Opus (or whichever strong model you pick) can't be copied into a small network:
its weights are closed, and nothing outside Anthropic can change them. What this
does instead is get the most out of it and pass its thinking down:

Think first
    Before a hard task, the strong model looks at the screen and writes a short
    plan: what "done" looks like, the steps, how to check each one, and the traps
    (ads, sign-ins, sensitive steps). The fast model then carries the plan out, so
    cheap clicks follow expensive thinking.

Playbooks
    A plan that led to a finished task is saved. The next similar request (matched
    by meaning-ish word overlap, not exact text) reuses it with no strong-model call:
    the agent gets better at your kinds of tasks the more it does them. Plans that
    failed are dropped.

Effort
    ``claude-code:opus@high`` (or ``@max``) asks Claude Code to think harder for that
    model. The strong tier defaults to high, the fast tier stays low.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .learning import DEFAULT_DIR, HEAVY_HINTS, featurize

PLAN_SYSTEM = """You plan computer tasks for an agent that sees the screen and controls the \
mouse and keyboard. Think the task through carefully, then write a plan another, \
smaller model will follow step by step.

Write plain text, at most 14 short lines:
GOAL: what the user really wants (read between the lines of short requests)
DONE WHEN: what the screen shows when it's finished
STEPS: numbered, each one concrete and checkable ("open chrome and go to youtube.com")
WATCH OUT: traps on the way (ads, pop-ups, sign-in walls, cookie banners, wrong
results, sensitive steps like send/pay/delete that need the user's yes)

Use legal sources only. Never invent personal facts about the user: plan to ask."""

Complete = Callable[[str, str, Optional[bytes]], Awaitable[str]]


SIMPLE = re.compile(r"^\s*(please\s+)?(open|launch|start|close|minimi[sz]e|maximi[sz]e|type|press|"
                    r"click|scroll|go to|switch to|copy|paste|undo|save|zoom)\b[^,;.]*$", re.I)


def needs_plan(instruction: str, tier: str = "fast") -> bool:
    """Plan anything that needs judgement; skip direct commands like 'open notepad'.

    Short wishes ("i wanna watch a movie") need the most thinking: the agent has to
    work out what the user means, so they are planned too."""
    text = instruction.strip()
    if tier == "strong" or HEAVY_HINTS.search(text):
        return True
    return not (SIMPLE.match(text) and len(text.split()) <= 8)


def _cosine(a: Dict[int, float], b: Dict[int, float]) -> float:
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class Playbook:
    instruction: str
    plan: str
    wins: int = 1
    losses: int = 0
    ts: float = 0.0


class PlaybookMemory:
    DIM = 2048

    def __init__(self, path: Optional[str] = None, threshold: float = 0.62, max_items: int = 300):
        self.path = path or os.path.join(DEFAULT_DIR, "playbooks.json")
        self.threshold = threshold
        self.max_items = max_items
        self.items: List[Playbook] = []
        self.load()

    def _vec(self, text: str) -> Dict[int, float]:
        return featurize(text, self.DIM)

    def find(self, instruction: str) -> Optional[Playbook]:
        q = self._vec(instruction)
        best, score = None, 0.0
        for p in self.items:
            if p.losses > p.wins:
                continue
            s = _cosine(q, self._vec(p.instruction))
            if s > score:
                best, score = p, s
        return best if score >= self.threshold else None

    def record(self, instruction: str, plan: str, success: bool) -> None:
        if not plan.strip():
            return
        for p in self.items:
            if p.plan == plan:
                if success:
                    p.wins += 1
                else:
                    p.losses += 1
                p.ts = time.time()
                break
        else:
            if not success:
                return
            self.items.append(Playbook(instruction, plan, ts=time.time()))
        self.items = [p for p in self.items if p.losses <= p.wins + 1]
        self.items.sort(key=lambda p: p.ts, reverse=True)
        del self.items[self.max_items:]
        self.save()

    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as f:
                self.items = [Playbook(**d) for d in json.load(f)]
        except Exception:
            self.items = []

    def save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump([asdict(p) for p in self.items], f, indent=1)
            os.replace(tmp, self.path)
        except Exception:
            pass


class Thinker:
    """Makes (or recalls) a plan for a task; learns which plans worked."""

    def __init__(self, complete: Optional[Complete], memory: Optional[PlaybookMemory] = None,
                 timeout: float = 90.0, enabled: bool = True):
        self.complete = complete
        self.memory = memory if memory is not None else PlaybookMemory()
        self.timeout = timeout
        self.enabled = enabled and complete is not None
        self.plans_made = 0
        self.plans_reused = 0

    async def plan_for(self, instruction: str, image: Optional[bytes] = None,
                       tier: str = "fast") -> Optional[Dict[str, str]]:
        """{"plan": text, "source": "playbook" | "strong model"} or None."""
        if not self.enabled or not needs_plan(instruction, tier):
            return None
        known = self.memory.find(instruction)
        if known is not None:
            self.plans_reused += 1
            return {"plan": known.plan, "source": "playbook"}
        import asyncio
        try:
            text = await asyncio.wait_for(
                self.complete(PLAN_SYSTEM, f"TASK: {instruction}\n\nThe current screen is "
                              f"attached{'' if image else ' (not available)'}.", image),
                self.timeout)
        except Exception:
            return None                         # no plan: the agent still works without one
        text = re.sub(r"^```\w*|```$", "", (text or "").strip()).strip()
        if not text:
            return None
        self.plans_made += 1
        return {"plan": text[:3000], "source": "strong model"}

    def finished(self, instruction: str, plan: Optional[str], success: bool) -> None:
        if plan:
            self.memory.record(instruction, plan, success)


def plan_note(plan: Dict[str, str]) -> str:
    return (f"PLAN (from {plan['source']}; follow it step by step, check each step on the "
            f"screen, and adapt if the screen differs):\n{plan['plan']}")
