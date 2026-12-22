"""
Model routing: cheap models for easy steps, strong models for hard tasks.

``TieredPolicy`` holds a *fast* policy (e.g. Claude Haiku, Gemini Flash, a
local Ollama model) and a *strong* one (e.g. Claude Opus / Sonnet, GPT).

Per task:
  1. A remembered keyboard-only skill for this exact instruction is replayed
     with no model call at all (zero tokens).
  2. Otherwise the learned router (``Experience``) picks a starting tier.
  3. On the fast tier, the task is handed to the strong tier when the model
     asks to (``escalate``), an action is blocked or fails, the same action
     repeats with nothing changing, or the fast tier has used up its step budget.
  4. When the task ends, the router learns which tier was really needed
     (backprop on its small ReLU network), and clean runs are saved as skills.

The user can pin a tier at any time (``mode = "fast" | "strong" | "auto"``)
or swap either model while the session runs.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

from .events import INFO_KINDS, Action, ActionKind, ActionResult, ResultStatus
from .frames import signature, signature_distance
from .learning import POINTER_KINDS, VERIFY_WAIT, Experience, Skill
from .policy import PolicyContext, StreamingPolicy


class TieredPolicy(StreamingPolicy):
    MODES = ("auto", "fast", "strong")

    def __init__(self, fast: StreamingPolicy, strong: Optional[StreamingPolicy] = None,
                 experience: Optional[Experience] = None, mode: str = "auto",
                 fast_step_budget: int = 12, repeat_limit: int = 2,
                 replay_skills: bool = True, on_switch=None,
                 token_budget: Optional[int] = None,
                 match_tolerance: float = 10.0, max_verify_waits: int = 8,
                 thinker: Any = None, plan_grace: float = 1.5):
        self.fast = fast
        self.strong = strong or fast
        self.experience = experience or Experience()
        self.mode = mode if mode in self.MODES else "auto"
        self.fast_step_budget = fast_step_budget
        self.repeat_limit = repeat_limit
        self.replay_skills = replay_skills
        self.on_switch = on_switch
        self.match_tolerance = match_tolerance      # mean |diff| of screen fingerprints
        self.max_verify_waits = max_verify_waits
        self.thinker = thinker                      # thinking.Thinker: strong model plans first
        self.plan_grace = plan_grace                # wait this long for a plan, then act anyway
        self._plan_task = None
        # Estimated input tokens allowed per task (None = unlimited).
        self.token_budget = token_budget
        self.reset_state()

    # ── public controls ──
    def set_mode(self, mode: str) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode = mode
        if mode != "auto":
            self._switch(mode, f"user chose {mode}")

    def set_model(self, tier: str, policy: StreamingPolicy) -> None:
        if tier == "fast":
            self.fast = policy
        elif tier == "strong":
            self.strong = policy
        else:
            raise ValueError("tier must be fast or strong")

    @property
    def tier(self) -> str:
        return self._tier

    def usage(self) -> Dict[str, Any]:
        out = {}
        for name, p in (("fast", self.fast), ("strong", self.strong)):
            u = getattr(p, "usage", None)
            if u is not None:
                out[name] = dict(u)
        out["skill_replays"] = self.skill_replays
        out["skill_handoffs"] = self.handoffs
        return out

    # ── lifecycle ──
    def reset_state(self) -> None:
        self._tier = "fast"
        self._chosen = False
        self._escalated = False
        self._replaying: Optional[Skill] = None
        self._replay_i = 0
        self._replay_waits = 0
        self._replayed_all = False
        self.handoffs = getattr(self, "handoffs", 0)
        self._hint: Optional[str] = None
        self._plan: Optional[str] = None
        task = getattr(self, "_plan_task", None)
        if task is not None and not task.done():
            task.cancel()
        self._plan_task = None
        self.skill_replays = getattr(self, "skill_replays", 0)
        self._task_tokens_start = self._tokens_used() if hasattr(self, "fast") else 0

    def _tokens_used(self) -> int:
        seen, total = set(), 0
        for p in (self.fast, self.strong):
            if id(p) not in seen:
                seen.add(id(p))
                total += getattr(p, "usage", {}).get("tokens_est", 0)
        return total

    def task_tokens(self) -> int:
        return self._tokens_used() - self._task_tokens_start

    async def reset(self) -> None:
        self.reset_state()
        for p in {id(self.fast): self.fast, id(self.strong): self.strong}.values():
            await p.reset()

    def _switch(self, tier: str, why: str) -> None:
        if tier != self._tier:
            self._tier = tier
            if tier == "strong":
                self._escalated = True
            if self.on_switch:
                self.on_switch(tier, why)
        else:
            self._tier = tier

    def _choose(self, instruction: str) -> None:
        if self.mode != "auto":
            self._switch(self.mode, f"pinned to {self.mode}")
        else:
            tier, _ = self.experience.choose_tier(instruction)
            self._switch(tier, "router choice")
        self._chosen = True

    def _needs_escalation(self, history: Sequence[ActionResult]) -> Optional[str]:
        if self.mode != "auto" or self._tier == "strong":
            return None
        if not history:
            return None
        last = history[-1]
        if last.action.kind == ActionKind.ESCALATE:
            return f"model asked: {last.detail or 'needs a stronger model'}"
        if last.status in (ResultStatus.FAILED, ResultStatus.BLOCKED):
            return f"{last.action.kind.value} {last.status.value}"
        inputs = [r for r in history if r.status == ResultStatus.EXECUTED
                  and r.action.kind != ActionKind.WAIT
                  and r.action.kind not in INFO_KINDS]
        if len(inputs) >= self.fast_step_budget:
            return f"fast model used {len(inputs)} steps"
        sig = [json.dumps([r.action.kind.value, r.action.model_params or r.action.params],
                          sort_keys=True) for r in inputs[-(self.repeat_limit + 1):]]
        if len(sig) == self.repeat_limit + 1 and len(set(sig)) == 1:
            return "repeating the same action"
        return None

    # ── skill replay ──
    def _screen_matches(self, ctx: PolicyContext, step: Dict[str, Any]) -> bool:
        f = ctx.frame
        if f is None or not step.get("sig"):
            return False
        now = signature(f.thumb, f.thumb_w, f.thumb_h)
        return signature_distance(now, bytes(step["sig"])) <= self.match_tolerance

    def _start_replay(self, ctx: PolicyContext) -> bool:
        skill = self.experience.skills.find(ctx.instruction)
        if skill is None:
            return False
        f = ctx.frame
        size_ok = skill.screen is None or (f is not None and [f.width, f.height] == skill.screen)
        if skill.replayable and size_ok:
            self._replaying, self._replay_i, self._replay_waits = skill, 0, 0
            self.skill_replays += 1
            return True
        self._hint = "; ".join(f"{s['kind']} {json.dumps(s['params'])}" for s in skill.steps[:12])
        return False

    def _handoff(self, ctx: PolicyContext, why: str) -> None:
        """Stop replaying; the model continues from where the skill got to."""
        skill = self._replaying
        self._replaying = None
        self.handoffs += 1
        if skill is not None:
            done = skill.steps[:self._replay_i]
            rest = skill.steps[self._replay_i:]
            self._hint = (f"steps already done by a saved routine: "
                          f"{'; '.join(s['kind'] for s in done) or 'none'}. Replay stopped "
                          f"because {why}. Remaining steps last time: "
                          + "; ".join(f"{s['kind']} {json.dumps(s['params'])}" for s in rest[:8]))
        if self.on_switch:
            self.on_switch(self._tier, f"saved routine handed over: {why}")

    def _replay_next(self, ctx: PolicyContext) -> Optional[List[Action]]:
        """Next actions of the skill, or None if replay must hand over."""
        skill = self._replaying
        assert skill is not None
        last = ctx.history[-1] if ctx.history else None
        if last is not None and last.status not in (ResultStatus.EXECUTED,):
            self._handoff(ctx, f"{last.action.kind.value} was {last.status.value}")
            return None
        steps = skill.steps
        if self._replay_i >= len(steps):
            self._replayed_all = True
            return [Action(ActionKind.DONE, {"summary": "done with a saved routine (no AI call)"},
                           "learned skill")]
        out: List[Action] = []
        while self._replay_i < len(steps):
            st = steps[self._replay_i]
            kind = ActionKind(st["kind"])
            if kind in POINTER_KINDS:
                if out:
                    break               # verify pointer steps on a fresh screen
                if not self._screen_matches(ctx, st):
                    if self._replay_waits < self.max_verify_waits:
                        self._replay_waits += 1     # maybe still loading: look again shortly
                        return [Action(ActionKind.WAIT, {"seconds": 0.25}, VERIFY_WAIT)]
                    self._handoff(ctx, "the screen looks different from last time")
                    return None
                self._replay_waits = 0
                out.append(Action(kind, dict(st["params"]), "learned skill"))
                self._replay_i += 1
                break
            out.append(Action(kind, dict(st["params"]), "learned skill"))
            self._replay_i += 1
        return out

    # ── deciding ──
    async def stream_step(self, ctx: PolicyContext) -> AsyncIterator[Action]:
        if not self._chosen and ctx.instruction_final:
            self._chosen = True
            if self.replay_skills and not ctx.history and self._start_replay(ctx):
                pass
            else:
                self._choose(ctx.instruction)
            if self._replaying is None:
                await self._think(ctx)
        if self._replaying is not None:
            acts = self._replay_next(ctx)
            if acts is not None:
                for a in acts:
                    yield a
                return
            self._choose(ctx.instruction)       # handed over: pick a model, carry on
        if self._replayed_all:
            return
        if not self._chosen:
            # instruction still arriving: let the fast model take safe first steps
            self._tier = "fast" if self.mode != "strong" else "strong"

        if self.token_budget is not None and self.task_tokens() >= self.token_budget:
            yield Action(ActionKind.DONE, {"summary": f"stopped: token budget of "
                                                      f"{self.token_budget} reached",
                                           "failed": True}, "budget")
            return
        why = self._needs_escalation(ctx.history)
        if why:
            self._switch("strong", why)
        if self._hint:
            ctx.memo["hint"] = self._hint
        self._take_plan(ctx)
        policy = self.strong if self._tier == "strong" else self.fast
        if hasattr(policy, "stream_step"):
            async for a in policy.stream_step(ctx):
                yield a
        else:
            for a in await policy.step(ctx):
                yield a

    async def step(self, ctx: PolicyContext) -> List[Action]:
        return [a async for a in self.stream_step(ctx)]

    async def _think(self, ctx: PolicyContext) -> None:
        """Strong model plans the task (or a saved playbook is reused).

        Planning runs in the background: the agent waits at most ``plan_grace``
        seconds, then starts acting; the plan joins the prompt when it's ready."""
        ctx.memo.pop("plan", None)
        if self.thinker is None or ctx.history:
            return
        import asyncio
        frame = ctx.frame
        self._plan_task = asyncio.ensure_future(self.thinker.plan_for(
            ctx.instruction, frame.image if frame else None, self._tier))
        await asyncio.wait({self._plan_task}, timeout=self.plan_grace)
        if not self._plan_task.done() and self.on_switch:
            self.on_switch(self._tier, "thinking: the strong model is planning, starting now")
        self._take_plan(ctx)

    def _take_plan(self, ctx: PolicyContext) -> None:
        task = self._plan_task
        if task is None or not task.done():
            return
        self._plan_task = None
        got = None if task.cancelled() or task.exception() else task.result()
        if got:
            from .thinking import plan_note
            self._plan = got["plan"]
            ctx.memo["plan"] = plan_note(got)
            if self.on_switch:
                self.on_switch(self._tier, f"plan ready ({got['source']})")

    # ── learning ──
    def task_finished(self, instruction: str, history: Sequence[ActionResult],
                      success: bool) -> None:
        if self.thinker is not None and self._plan:
            self.thinker.finished(instruction, self._plan, success)
        if self._replayed_all:
            if success and not any(r.status in (ResultStatus.FAILED, ResultStatus.BLOCKED)
                                   for r in history):
                self.experience.skills.record_success(instruction, history)
            else:
                self.experience.skills.record_failure(instruction)
            self.experience.save()
            return
        needed = "strong" if (self._escalated or self._tier == "strong") else "fast"
        if self.mode != "auto" and needed == "strong" and not self._escalated:
            # user pinned strong: that says nothing about whether fast would do
            if success:
                self.experience.skills.record_success(instruction, history)
            self.experience.save()
            return
        self.experience.learn(instruction, needed, success, history)
