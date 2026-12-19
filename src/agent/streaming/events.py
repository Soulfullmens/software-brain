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
    # Size of ``image`` in pixels. A model answers in these coordinates; the
    # policy scales them back to screen coordinates (width x height).
    image_w: int = 0
    image_h: int = 0
    # Optional renderer: render(region, max_width) -> (jpeg, w, h), where region
    # is (x, y, w, h) in screen pixels or None for the whole screen. Lets a
    # policy ask for a smaller screenshot or a sharp close-up on demand.
    render: Optional[Any] = None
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
    # True when ``text`` is the whole utterance so far (speech-to-text revises
    # its guess as you talk), not a piece to append.
    replace: bool = False


class ActionKind(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    DRAG = "drag"
    LAUNCH = "launch"       # start an app by name (whitelisted in DesktopToolV2)
    TYPE = "type"
    KEY = "key"
    SCROLL = "scroll"
    MOVE = "move"
    CLICK_ELEMENT = "click_element"   # press a named button/link from the accessibility tree
    SET_TEXT = "set_text"             # fill a named field from the accessibility tree
    WAIT = "wait"
    ANNOTATE = "annotate"   # draw a hint for the user; never touches input
    ZOOM = "zoom"           # model asks for a close-up of a region next time
    ESCALATE = "escalate"   # model asks to hand the task to a stronger model
    DONE = "done"           # policy declares the task finished
    NOTE = "note"           # save something learned for the user; never touches input
    # Helpers (assistant.py): ask, learn, files. None of them touches mouse/keyboard.
    ASK_USER = "ask_user"
    ASK_AI = "ask_ai"
    REMEMBER = "remember"
    PREPARE_RESUME = "prepare_resume"
    LOG_APPLICATION = "log_application"


# Kinds that drive the real mouse/keyboard and so must pass the safety gate.
INPUT_KINDS = {ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.DRAG,
               ActionKind.LAUNCH, ActionKind.TYPE, ActionKind.KEY,
               ActionKind.SCROLL, ActionKind.MOVE, ActionKind.CLICK_ELEMENT,
               ActionKind.SET_TEXT}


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
    # Params as the model wrote them (screenshot coordinates), before scaling
    # to the real screen. Shown back to the model in its action history.
    model_params: Optional[Dict[str, Any]] = None
    # Fingerprint of the screen right before this action ran (frames.signature)
    # and the screen size, so a learned skill can check it is safe to replay.
    screen_sig: Optional[bytes] = None
    screen_size: Optional[Tuple[int, int]] = None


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
    ACTION_STARTED = "action_started"   # about to run: show the user what and where
    ACTION_RESULT = "action_result"
    HUMAN_OVERRIDE = "human_override"
    PAUSED = "paused"
    RESUMED = "resumed"
    INTERRUPTED = "interrupted"
    TURN_DONE = "turn_done"     # one task finished; session keeps running
    ERROR = "error"
    FINISHED = "finished"


@dataclass
class LoopEvent:
    type: LoopEventType
    data: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


# Actions that never touch mouse or keyboard and are not steps of a skill.
INFO_KINDS = {ActionKind.DONE, ActionKind.ANNOTATE, ActionKind.ZOOM, ActionKind.ESCALATE,
              ActionKind.NOTE, ActionKind.ASK_USER, ActionKind.ASK_AI, ActionKind.REMEMBER,
              ActionKind.PREPARE_RESUME, ActionKind.LOG_APPLICATION}

