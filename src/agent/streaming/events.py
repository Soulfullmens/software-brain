"""
Event types for the streaming (continuous perceive -> act) agent loop.

Everything that flows through the loop is one of these small dataclasses, so
that the perception, decision and action stages can run concurrently and be
observed from the outside (CLI, UI, logs, tests).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

_ids = itertools.count(1)


def _next_id(prefix: str) -> str:
    return f"{prefix}_{next(_ids)}"


@dataclass
class Frame:
    """One captured screen frame.

    ``thumb`` is a small grayscale buffer (``thumb_w * thumb_h`` bytes) used for
    cheap change detection. ``image`` is the optional full-resolution encoded
    image (PNG bytes) for a vision model; sources may leave it ``None``.
    """
    seq: int
    ts: float
    width: int
    height: int
    thumb: bytes
    thumb_w: int
    thumb_h: int
    image: Optional[bytes] = None
    changed_ratio: float = 1.0
    # Dirty regions in screen coordinates: (x, y, w, h)
    dirty: List[Tuple[int, int, int, int]] = field(default_factory=list)
    keyframe: bool = False


@dataclass
class InstructionChunk:
    """A piece of the user's instruction, as it arrives (typed or transcribed)."""
    text: str
    final: bool = False
    ts: float = field(default_factory=time.time)


class ActionKind(str, Enum):
    CLICK = "click"
    TYPE = "type"
    KEY = "key"
    SCROLL = "scroll"
    MOVE = "move"
    WAIT = "wait"
    ANNOTATE = "annotate"   # draw a hint for the user; never touches input
    DONE = "done"           # policy declares the task finished


# Kinds that drive the real mouse/keyboard and so must pass the safety gate.
INPUT_KINDS = {ActionKind.CLICK, ActionKind.TYPE, ActionKind.KEY,
               ActionKind.SCROLL, ActionKind.MOVE}


@dataclass
class Action:
    kind: ActionKind
    params: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    # Policy may flag an action as sensitive (send, pay, delete...) to force a
    # confirmation pause even if the kernel would allow it.
    sensitive: bool = False
    id: str = field(default_factory=lambda: _next_id("act"))
    # Seq of the frame the policy was looking at when it chose this action.
    based_on_frame: int = -1
    created_ts: float = field(default_factory=time.time)


class ResultStatus(str, Enum):
    EXECUTED = "executed"
    BLOCKED = "blocked"         # safety gate refused
    DECLINED = "declined"       # user declined a confirmation
    CANCELLED = "cancelled"     # interrupted / human override
    FAILED = "failed"           # executor raised or reported an error


@dataclass
class ActionResult:
    action: Action
    status: ResultStatus
    detail: str = ""
    output: Any = None
    # created -> finished, i.e. how long the action waited + ran
    latency_ms: float = 0.0
    ts: float = field(default_factory=time.time)


class LoopEventType(str, Enum):
    STARTED = "started"
    FRAME = "frame"
    INSTRUCTION = "instruction"
    PLANNED = "planned"
    CONFIRM_REQUIRED = "confirm_required"
    ACTION_RESULT = "action_result"
    HUMAN_OVERRIDE = "human_override"
    PAUSED = "paused"
    RESUMED = "resumed"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    FINISHED = "finished"


@dataclass
class LoopEvent:
    type: LoopEventType
    data: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
