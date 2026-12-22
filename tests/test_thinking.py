"""Tests for thinking first (strong-model plans), playbooks and model effort."""
import asyncio

import pytest

from src.agent.streaming.events import Action, ActionKind
from src.agent.streaming.learning import Experience
from src.agent.streaming.policy import PolicyContext, StreamingPolicy
from src.agent.streaming.router import TieredPolicy
from src.agent.streaming.thinking import PlaybookMemory, Thinker, needs_plan, plan_note


def memory(tmp_path):
    return PlaybookMemory(str(tmp_path / "playbooks.json"))


class Planner:
    def __init__(self, text="GOAL: x\nSTEPS: 1. open chrome"):
        self.text, self.calls = text, []

    async def __call__(self, system, user, image):
        self.calls.append((system, user, image))
        return self.text


def test_needs_plan():
    assert not needs_plan("open notepad")
    assert needs_plan("research the best laptops under 60000 and compare them")
    assert needs_plan("open notepad", tier="strong")
    assert needs_plan("find a good movie that is free and legal to watch tonight please")
    assert needs_plan("i wanna watch a movie")
    assert not needs_plan("type hello world")


class TestPlaybooks:
    def test_similar_requests_reuse_a_plan(self, tmp_path):
        m = memory(tmp_path)
        m.record("find a free horror movie and play it", "PLAN A", success=True)
        assert m.find("find a free adventure movie and play it").plan == "PLAN A"
        assert m.find("write an email to my landlord") is None

    def test_failed_plans_are_not_saved_and_bad_ones_dropped(self, tmp_path):
        m = memory(tmp_path)
        m.record("compare laptop prices", "P", success=False)
        assert m.items == []
        m.record("compare laptop prices", "P", success=True)
        for _ in range(3):
            m.record("compare laptop prices", "P", success=False)
        assert m.find("compare laptop prices") is None

    def test_saved_to_disk(self, tmp_path):
        memory(tmp_path).record("summarise this article into notes", "P", success=True)
        assert memory(tmp_path).find("summarise this article into notes").plan == "P"


class TestThinker:
    def test_strong_model_plans_once_then_playbook(self, tmp_path):
        planner = Planner()
        t = Thinker(planner, memory(tmp_path))
        task = "research flights to goa and compare the three cheapest"
        got = asyncio.run(t.plan_for(task, b"jpeg"))
        assert got["source"] == "strong model" and planner.calls[0][2] == b"jpeg"
        t.finished(task, got["plan"], success=True)
        again = asyncio.run(t.plan_for("research flights to goa and compare the cheapest"))
        assert again["source"] == "playbook" and len(planner.calls) == 1

    def test_simple_tasks_skip_planning(self, tmp_path):
        planner = Planner()
        assert asyncio.run(Thinker(planner, memory(tmp_path)).plan_for("open notepad")) is None
        assert planner.calls == []

    def test_planner_failure_is_harmless(self, tmp_path):
        async def broken(*a):
            raise RuntimeError("model down")
        t = Thinker(broken, memory(tmp_path))
        assert asyncio.run(t.plan_for("research and compare the best phones this year")) is None

    def test_note_text(self):
        assert "PLAN (from playbook" in plan_note({"plan": "x", "source": "playbook"})


class Recorder(StreamingPolicy):
    def __init__(self):
        self.seen = []

    async def step(self, ctx):
        self.seen.append(ctx.memo.get("plan"))
        return [Action(ActionKind.DONE, {"summary": "ok"})]


def test_router_plans_before_the_fast_model_acts(tmp_path):
    fast = Recorder()
    exp = Experience(str(tmp_path / "experience.json"))
    t = Thinker(Planner("STEPS: 1. open youtube"), memory(tmp_path))
    r = TieredPolicy(fast, fast, experience=exp, mode="fast", thinker=t)
    task = "search youtube for a beginner python course and play the best one"
    ctx = PolicyContext(instruction=task, instruction_final=True, frame=None, history=[],
                        pending=[])
    asyncio.run(r.step(ctx))
    assert fast.seen and "open youtube" in fast.seen[0]
    r.task_finished(task, [], success=True)
    assert t.memory.find(task) is not None


def test_prompt_includes_the_plan():
    from src.agent.streaming.policy import ModelStreamingPolicy

    async def complete(s, u, i):
        return "{}"
    p = ModelStreamingPolicy(complete=complete)
    ctx = PolicyContext(instruction="x", instruction_final=True, frame=None, history=[],
                        pending=[], memo={"plan": "PLAN (from strong model…): 1. do it"})
    assert "1. do it" in p.build_prompt(ctx)


def test_effort_suffix():
    from src.agent.streaming.models import make_model
    h = make_model("claude-code:opus@max")
    argv = h.session.argv("sys")
    assert argv[argv.index("--model") + 1] == "opus" and argv[argv.index("--effort") + 1] == "max"
    assert make_model("claude-code:haiku").session.effort == "low"
    with pytest.raises(ValueError):
        make_model("claude-code:opus@ultra")


def test_slow_plan_does_not_block_the_first_action(tmp_path):
    class Slow(Planner):
        async def __call__(self, system, user, image):
            await asyncio.sleep(0.3)
            return "STEPS: 1. late plan"
    fast = Recorder()
    r = TieredPolicy(fast, fast, experience=Experience(str(tmp_path / "e.json")), mode="fast",
                     thinker=Thinker(Slow(), memory(tmp_path)), plan_grace=0.01)
    task = "find me something good to learn about on youtube"

    async def run():
        ctx = PolicyContext(instruction=task, instruction_final=True, frame=None, history=[],
                            pending=[])
        await r.step(ctx)               # acts before the plan arrives
        await asyncio.sleep(0.4)
        ctx.history.append(object())
        await r.step(ctx)               # next decision sees it
    asyncio.run(run())
    assert fast.seen[0] is None and "late plan" in fast.seen[1]
