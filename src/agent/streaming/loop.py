"""
StreamingAgentLoop: continuous perceive -> decide -> act.

Four asyncio tasks run at the same time instead of one after another:

    perceive  : capture at ``fps``, diff, keep only the latest changed frame
    listen    : receive the instruction in chunks (typing / speech-to-text)
    decide    : wake on any new observation, ask the policy for actions
    act       : pull actions off a queue, gate them, execute, report back

So the screen keeps being watched while an action runs, the policy can start
before the instruction is complete, and a slow model call never stalls
perception. Safety (human override, confirmation pauses, SecurityKernel)
sits in front of every input action; see ``safety.py``.
"""
from __future__ import annotations

import asyncio
import inspect
import statistics
import time
from collections import deque
from typing import Any, AsyncIterable, Callable, Deque, Dict, List, Optional, Set, Union

from .assistant import ASSIST_KINDS
from .events import (Action, ActionKind, ActionResult, Frame, INPUT_KINDS,
                     InstructionChunk, LoopEvent, LoopEventType, ResultStatus)
from .executor import ActionExecutor, DryRunExecutor
from .frames import FrameDiffer, FrameSource, signature
from .policy import PolicyContext, StreamingPolicy
from .safety import ConfirmFn, HumanOverrideMonitor, SafetyGate, deny_all

EventHandler = Callable[[LoopEvent], Any]
InstructionInput = Union[None, str, AsyncIterable[Union[str, InstructionChunk]]]


class StreamingAgentLoop:
    def __init__(self, source: FrameSource, policy: StreamingPolicy,
                 executor: Optional[ActionExecutor] = None,
                 gate: Optional[SafetyGate] = None,
                 confirm: ConfirmFn = deny_all,
                 fps: float = 10.0,
                 differ: Optional[FrameDiffer] = None,
                 override: Optional[HumanOverrideMonitor] = None,
                 max_actions: int = 200,
                 max_seconds: float = 600.0,
                 idle_timeout: float = 5.0,
                 confirm_timeout: float = 60.0,
                 max_wait_action: float = 5.0,
                 on_event: Optional[EventHandler] = None,
                 keep_events: int = 1000,
                 persistent: bool = False,
                 settle_timeout: float = 0.4,
                 preview_delay: float = 0.0,
                 assistant: Any = None):
        self.source = source
        self.policy = policy
        self.executor = executor or DryRunExecutor()
        self.gate = gate or SafetyGate()
        self.confirm = confirm
        self.period = 1.0 / max(fps, 0.1)
        self.differ = differ or FrameDiffer()
        self.override = override or HumanOverrideMonitor(self.executor.cursor_position)
        self.max_actions = max_actions
        self.max_seconds = max_seconds
        self.idle_timeout = idle_timeout
        self.confirm_timeout = confirm_timeout
        self.max_wait_action = max_wait_action
        self.on_event = on_event
        self.events: Deque[LoopEvent] = deque(maxlen=keep_events)
        # persistent=True: an always-on session. "done" ends the current task,
        # not the loop; the next instruction starts a new task. Stop with
        # interrupt() (or max_seconds).
        self.persistent = persistent
        # After an input action, wait (at most this long) for a screen capture
        # taken after it, so the policy sees the effect of what it just did.
        self.settle_timeout = settle_timeout
        # Pause this long before a click/drag after announcing it, so an on-screen
        # marker can show the user where the agent is about to click.
        self.preview_delay = preview_delay
        # assistant.Assistant: ask_user / ask_ai / remember / files / tracker.
        self.assistant = assistant
        # Give up on a task after this many model errors in a row, instead of
        # retrying forever (e.g. the network is down).
        self.max_policy_errors = 3
        self._policy_errors = 0

        # state
        self.instruction = ""
        self.instruction_final = False
        self.latest_frame: Optional[Frame] = None
        self.history: List[ActionResult] = []
        self.memo: Dict[str, Any] = {}
        self.paused = False
        self.status = "idle"
        self.turns = 0
        self._turn_start = 0        # index into history where this task began
        self._turn_done = False

        self._queue: Deque[Action] = deque()
        self._queue_ready = asyncio.Event()
        self._wake = asyncio.Event()
        self._wake_reasons: Set[str] = set()
        self._instr_q: "asyncio.Queue[InstructionChunk]" = asyncio.Queue()
        self._finished = asyncio.Event()
        self._inflight: Optional[Action] = None
        self._deciding = False
        self._last_activity = time.monotonic()
        self._frames_captured = 0
        self._frames_emitted = 0
        self._policy_calls = 0
        self._policy_ms: List[float] = []
        self._first_action_ms: List[float] = []
        self._last_capture_ts = 0.0
        self._last_input_end = 0.0
        self._captured = asyncio.Event()

    # ── public control (safe to call from other tasks, UI handlers, voice) ──

    def feed(self, text: str, final: bool = False, replace: bool = False) -> None:
        """Push the next piece of the instruction (``replace``: the whole text so far)."""
        self._instr_q.put_nowait(InstructionChunk(text=text, final=final, replace=replace))

    def set_pointer(self, x: int, y: int, source: str = "hand") -> None:
        """Where the user is pointing (screen pixels). The policy sees it while fresh."""
        self.memo["pointer"] = {"x": int(x), "y": int(y), "ts": time.monotonic(),
                                "source": source}

    def inject(self, action: Action) -> None:
        """Run an action the user asked for directly (e.g. an air-mouse pinch).

        It goes through the same safety gate as the model's actions.
        """
        self._queue.appendleft(action)
        self._emit(LoopEventType.PLANNED, id=action.id, kind=action.kind.value,
                   params=action.params, rationale=action.rationale)
        self._queue_ready.set()

    def pause(self, reason: str = "user") -> None:
        if not self.paused:
            self.paused = True
            dropped = self._drop_queue(f"paused: {reason}")
            self._emit(LoopEventType.PAUSED, reason=reason, dropped=dropped)

    def resume(self) -> None:
        if self.paused:
            self.paused = False
            self.override.sync()   # wherever the human left the cursor is fine
            self._emit(LoopEventType.RESUMED)
            self._poke("resume")

    def interrupt(self, reason: str = "user") -> None:
        """Stop now: drop everything queued and end the run."""
        dropped = self._drop_queue(f"interrupted: {reason}")
        self._emit(LoopEventType.INTERRUPTED, reason=reason, dropped=dropped)
        self._finish("interrupted")

    # ── main entry ──

    async def run(self, instruction: InstructionInput = None) -> Dict[str, Any]:
        self.status = "running"
        self._start = time.monotonic()
        self._emit(LoopEventType.STARTED, fps=round(1 / self.period, 2))
        tasks = [
            asyncio.create_task(self._perceive(), name="perceive"),
            asyncio.create_task(self._listen(), name="listen"),
            asyncio.create_task(self._decide(), name="decide"),
            asyncio.create_task(self._act(), name="act"),
            asyncio.create_task(self._watchdog(), name="watchdog"),
        ]
        if isinstance(instruction, str):
            self.feed(instruction, final=True)
        elif instruction is not None:
            tasks.append(asyncio.create_task(self._pump(instruction), name="pump"))

        await self._finished.wait()
        for t in tasks:
            t.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for t, r in zip(tasks, results):
            if isinstance(r, Exception) and not isinstance(r, asyncio.CancelledError):
                self._emit(LoopEventType.ERROR, task=t.get_name(), error=repr(r))
        try:
            await self.source.close()
        except Exception:
            pass
        summary = self.summary()
        self._emit(LoopEventType.FINISHED, **summary)
        return summary

    def summary(self) -> Dict[str, Any]:
        by_status: Dict[str, int] = {}
        for r in self.history:
            by_status[r.status.value] = by_status.get(r.status.value, 0) + 1
        lat = [r.latency_ms for r in self.history
               if r.status == ResultStatus.EXECUTED and r.action.kind in INPUT_KINDS]
        return {
            "status": self.status,
            "instruction": self.instruction,
            "tasks_completed": self.turns,
            "actions": by_status,
            "frames_captured": self._frames_captured,
            "frames_sent_to_policy": self._frames_emitted,
            "policy_calls": self._policy_calls,
            "policy_ms_p50": round(statistics.median(self._policy_ms), 1) if self._policy_ms else None,
            "first_action_ms_p50": (round(statistics.median(self._first_action_ms), 1)
                                    if self._first_action_ms else None),
            "action_latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
            "seconds": round(time.monotonic() - getattr(self, "_start", time.monotonic()), 2),
        }

    # ── tasks ──

    async def _pump(self, chunks: AsyncIterable[Union[str, InstructionChunk]]) -> None:
        last_final = False
        async for c in chunks:
            chunk = c if isinstance(c, InstructionChunk) else InstructionChunk(text=str(c))
            last_final = chunk.final
            self._instr_q.put_nowait(chunk)
        if not last_final:
            self._instr_q.put_nowait(InstructionChunk(text="", final=True))

    async def _listen(self) -> None:
        while True:
            chunk = await self._instr_q.get()
            if (self.instruction_final or self._turn_done) and chunk.text.strip():
                # A new instruction after the last one: start a new task. If the
                # old one was still running, the new command replaces it.
                if not self._turn_done:
                    self._drop_queue("replaced by a new instruction")
                self.instruction, self.instruction_final = "", False
                self._turn_start = len(self.history)
                self._turn_done = False
                self.memo.pop("answers", None)
                try:
                    await self.policy.reset()
                except Exception:
                    pass
            if self.paused and chunk.text.strip():
                self.resume()       # giving a new command hands control back
            if chunk.replace:
                self.instruction = chunk.text
            elif chunk.text:
                sep = "" if (not self.instruction or self.instruction.endswith(" ")
                             or chunk.text.startswith(" ")) else " "
                self.instruction += sep + chunk.text
            self.instruction_final = self.instruction_final or chunk.final
            self._emit(LoopEventType.INSTRUCTION, text=self.instruction,
                       final=self.instruction_final)
            self._poke("instruction")

    async def _perceive(self) -> None:
        while True:
            t0 = time.monotonic()
            frame = await self.source.capture()
            if frame is not None:
                self._frames_captured += 1
                self._last_capture_ts = time.monotonic()
                self._captured.set()
                out = self.differ.process(frame)
                # The policy always gets the newest capture; the differ only
                # decides whether a change is worth waking the policy for.
                self.latest_frame = frame
                if out is not None:
                    self._frames_emitted += 1
                    self._emit(LoopEventType.FRAME, seq=out.seq,
                               changed=round(out.changed_ratio, 3),
                               regions=len(out.dirty), keyframe=out.keyframe)
                    if out.changed_ratio > 0 or not self.history:
                        self._poke("frame")
            await asyncio.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    async def _decide(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            if self.paused or self._finished.is_set() or self._turn_done:
                continue
            if not self.instruction.strip():
                continue    # nothing asked yet; keep watching
            if (self._queue or self._inflight) and "instruction" not in self._wake_reasons:
                continue    # let queued actions run first; their results wake us again
            await self._settle()
            await self._note_window()
            if self.assistant is not None:
                try:
                    self.memo["knowledge"] = self.assistant.context(self.instruction)
                except Exception:
                    self.memo.pop("knowledge", None)
            reasons, self._wake_reasons = ",".join(sorted(self._wake_reasons)), set()
            ctx = PolicyContext(instruction=self.instruction,
                                instruction_final=self.instruction_final,
                                frame=self.latest_frame,
                                history=self.history[self._turn_start:],
                                pending=list(self._queue) + ([self._inflight] if self._inflight else []),
                                reason=reasons, memo=self.memo)
            self._deciding = True
            t0 = time.monotonic()
            seq = self.latest_frame.seq if self.latest_frame else -1
            turn = self._turn_start
            first = True
            try:
                if hasattr(self.policy, "stream_step"):
                    # Each action is queued (and starts running) as soon as the
                    # model has written it, while the rest of the reply streams.
                    async for a in self.policy.stream_step(ctx):
                        if first:
                            self._first_action_ms.append((time.monotonic() - t0) * 1000)
                            first = False
                        if self.paused or turn != self._turn_start or self._finished.is_set():
                            continue    # human took over / task replaced: drain, don't run
                        self._enqueue(a, seq)
                else:
                    for a in await self.policy.step(ctx):
                        if not self.paused:
                            self._enqueue(a, seq)
            except Exception as e:
                self._policy_failed(e)
            else:
                self._policy_errors = 0
            finally:
                self._deciding = False
            self._policy_calls += 1
            self._policy_ms.append((time.monotonic() - t0) * 1000)

    async def _act(self) -> None:
        while True:
            if not self._queue:
                self._queue_ready.clear()
                await self._queue_ready.wait()
                continue
            action = self._queue.popleft()
            self._inflight = action
            try:
                result = await self._run_one(action)
            finally:
                self._inflight = None
            if result is None:          # DONE in single-task mode
                return
            self._record(result)
            if action.kind == ActionKind.DONE:
                continue
            done_inputs = [r for r in self.history[self._turn_start:]
                           if r.action.kind in INPUT_KINDS]
            if len(done_inputs) >= self.max_actions:
                if self.persistent:
                    self._end_turn("action limit for this task reached", success=False)
                else:
                    self._finish("max_actions")
                    return

    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(min(0.25, self.idle_timeout / 4))
            now = time.monotonic()
            if now - self._start > self.max_seconds:
                self._drop_queue("time limit")
                self._finish("timeout")
                return
            idle = (not self.persistent and self.instruction_final and not self._queue
                    and self._inflight is None and not self._deciding and not self.paused)
            if idle and now - self._last_activity > self.idle_timeout:
                self._finish("idle")
                return

    # ── helpers ──

    async def _run_one(self, action: Action) -> Optional[ActionResult]:
        def result(status: ResultStatus, detail: str = "", output: Any = None) -> ActionResult:
            return ActionResult(action=action, status=status, detail=detail, output=output,
                                latency_ms=(time.time() - action.created_ts) * 1000)

        if action.kind == ActionKind.DONE:
            summary = str(action.params.get("summary", ""))
            if self.persistent:
                self._end_turn(summary, success=not action.params.get("failed", False))
                return result(ResultStatus.EXECUTED, summary)
            self._record(result(ResultStatus.EXECUTED, summary))
            self._task_finished(success=not action.params.get("failed", False))
            self._finish("done")
            return None
        if action.kind == ActionKind.WAIT:
            secs = min(float(action.params.get("seconds", 0.5) or 0), self.max_wait_action)
            await asyncio.sleep(max(0.0, secs))
            return result(ResultStatus.EXECUTED, f"waited {secs:.2f}s")
        if action.kind == ActionKind.ANNOTATE:
            # Overlays are rendered by the UI from this event; nothing is clicked.
            self._emit(LoopEventType.ACTION_STARTED, id=action.id, kind=action.kind.value,
                       params=action.params, rationale=action.rationale)
            return result(ResultStatus.EXECUTED, "annotation shown", dict(action.params))
        if action.kind == ActionKind.ZOOM:
            return result(ResultStatus.EXECUTED, "close-up will be shown next")
        if action.kind == ActionKind.NOTE:
            # Saved/shown by the UI from this event; nothing is clicked.
            return result(ResultStatus.EXECUTED, "noted", {"text": str(action.params.get("text", ""))})
        if action.kind in ASSIST_KINDS:
            if self.assistant is None:
                return result(ResultStatus.FAILED, f"{action.kind.value} is not available here")
            try:
                ok, detail, qa = await self.assistant.handle(action)
            except Exception as e:
                return result(ResultStatus.FAILED, repr(e))
            if qa:
                answers = self.memo.setdefault("answers", [])
                answers.append({"q": qa[0], "a": qa[1]})
                del answers[:-6]
            return result(ResultStatus.EXECUTED if ok else ResultStatus.FAILED, detail,
                          {"question": qa[0], "answer": qa[1]} if qa else None)
        if action.kind == ActionKind.ESCALATE:
            return result(ResultStatus.EXECUTED, str(action.params.get("reason", "")))

        # ── input actions: override -> gate -> confirm -> execute ──
        if self.override.human_took_over():
            self._emit(LoopEventType.HUMAN_OVERRIDE, id=action.id)
            self.pause("human moved the mouse")
            return result(ResultStatus.CANCELLED, "human took control")

        f = self.latest_frame
        if f is not None and action.screen_sig is None:
            action.screen_sig = signature(f.thumb, f.thumb_w, f.thumb_h)
            action.screen_size = (f.width, f.height)

        decision = await self.gate.check(action, self.instruction)
        if not decision.allowed:
            return result(ResultStatus.BLOCKED, f"[{decision.verdict}] {decision.reason}")

        if decision.needs_confirmation:
            self._emit(LoopEventType.CONFIRM_REQUIRED, id=action.id, kind=action.kind.value,
                       params=action.params, reason=decision.reason)
            try:
                ok = await asyncio.wait_for(self.confirm(action, decision.reason),
                                            self.confirm_timeout)
            except asyncio.TimeoutError:
                ok = False
            if not ok:
                return result(ResultStatus.DECLINED, decision.reason)
            if self.paused or self._finished.is_set():
                return result(ResultStatus.CANCELLED, "paused while awaiting confirmation")

        self._emit(LoopEventType.ACTION_STARTED, id=action.id, kind=action.kind.value,
                   params=action.params, rationale=action.rationale)
        if self.preview_delay and action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK,
                                                  ActionKind.DRAG):
            await asyncio.sleep(self.preview_delay)
        try:
            out = await self.executor.execute(action)
        except Exception as e:
            return result(ResultStatus.FAILED, repr(e))
        background = isinstance(out, dict) and bool(out.get("background"))
        if background:
            pass        # Background mode: the real pointer never moved
        elif action.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.MOVE,
                             ActionKind.CLICK_ELEMENT) and "x" in action.params:
            self.override.agent_moved_to(action.params.get("x", 0), action.params.get("y", 0))
        elif action.kind == ActionKind.DRAG:
            self.override.agent_moved_to(action.params.get("to_x", 0), action.params.get("to_y", 0))
        self._last_input_end = time.monotonic()
        return result(ResultStatus.EXECUTED, decision.reason, out)

    def _record(self, r: ActionResult) -> None:
        self.history.append(r)
        self._emit(LoopEventType.ACTION_RESULT, id=r.action.id, kind=r.action.kind.value,
                   params=r.action.params, status=r.status.value, detail=r.detail,
                   latency_ms=round(r.latency_ms, 1),
                   dry_run=isinstance(r.output, dict) and bool(r.output.get("dry_run")))
        self._touch()
        self._poke("result")

    async def _settle(self) -> None:
        """Wait for a capture newer than the last input action (bounded)."""
        deadline = time.monotonic() + self.settle_timeout
        while self._last_capture_ts <= self._last_input_end:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._captured.clear()
            try:
                await asyncio.wait_for(self._captured.wait(), remaining)
            except asyncio.TimeoutError:
                return

    def _enqueue(self, a: Action, seq: int) -> None:
        a.based_on_frame = seq
        self._queue.append(a)
        self._emit(LoopEventType.PLANNED, id=a.id, kind=a.kind.value,
                   params=a.params, rationale=a.rationale)
        self._touch()
        self._queue_ready.set()

    async def _note_window(self) -> None:
        """Tell the policy which window is in front, and if a click changed it.

        A new tab or window right after a click is often an ad or pop-up; the
        model is told so it can close it at once instead of carrying on there.
        """
        own = getattr(self.gate, "own_terminal", None)
        try:
            self.memo["own_terminal"] = bool(own is not None and own.focused())
        except Exception:
            self.memo["own_terminal"] = False
        get = getattr(self.executor, "window_title", None)
        if get is None:
            return
        try:
            title = await asyncio.to_thread(get)
        except Exception:
            return
        if not title:
            return
        prev = self.memo.get("window")
        self.memo["window"] = title
        last = self.history[-1] if len(self.history) > self._turn_start else None
        if prev and prev != title and last is not None and last.action.kind in INPUT_KINDS:
            self.memo["window_changed"] = {"from": prev, "to": title,
                                           "after": last.action.kind.value}
        else:
            self.memo.pop("window_changed", None)

    def _policy_failed(self, e: Exception) -> None:
        from .models import ModelAuthError
        self._policy_errors += 1
        fatal = isinstance(e, ModelAuthError)
        self._emit(LoopEventType.ERROR, task="policy",
                   error=str(e) if fatal else repr(e), fatal=fatal)
        if not fatal and self._policy_errors < self.max_policy_errors:
            return
        why = ("the model could not be reached (see the message above)" if fatal else
               f"the model failed {self._policy_errors} times in a row; stopped this task")
        self._policy_errors = 0
        if self.persistent:
            self._end_turn(why, success=False, learn=False)
        else:
            self._finish("model_error")

    def _end_turn(self, summary: str, success: bool = True, learn: bool = True) -> None:
        self._turn_done = True
        self.turns += 1
        dropped = self._drop_queue("task finished")
        self._emit(LoopEventType.TURN_DONE, instruction=self.instruction,
                   summary=summary, dropped=dropped, success=success)
        if learn:       # a broken model connection says nothing about the task
            self._task_finished(success)

    def _task_finished(self, success: bool) -> None:
        """Tell the policy how the task went, so it can learn from it."""
        hook = getattr(self.policy, "task_finished", None)
        if hook is None or not self.instruction.strip():
            return
        try:
            r = hook(self.instruction, self.history[self._turn_start:], success)
            if inspect.isawaitable(r):
                asyncio.ensure_future(r)
        except Exception as e:
            self._emit(LoopEventType.ERROR, task="learning", error=repr(e))

    def _drop_queue(self, why: str) -> int:
        n = 0
        while self._queue:
            a = self._queue.popleft()
            self.history.append(ActionResult(action=a, status=ResultStatus.CANCELLED, detail=why))
            n += 1
        return n

    def _poke(self, reason: str) -> None:
        self._wake_reasons.add(reason)
        self._wake.set()

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    def _finish(self, status: str) -> None:
        if not self._finished.is_set():
            self.status = status
            self._finished.set()

    def _emit(self, type_: LoopEventType, **data: Any) -> None:
        ev = LoopEvent(type=type_, data=data)
        self.events.append(ev)
        if self.on_event:
            try:
                r = self.on_event(ev)
                if inspect.isawaitable(r):
                    asyncio.ensure_future(r)
            except Exception:
                pass
