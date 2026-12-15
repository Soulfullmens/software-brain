"""
live_agent.py — let any AI model operate your computer.

Start a session, then type what you want done, one command after another.
Dry run by default: actions are printed, nothing touches your mouse/keyboard.

    python live_agent.py --model anthropic:claude-sonnet-5-5            # dry run
    python live_agent.py --model openai:gpt-5 --execute                 # really drive the PC
    python live_agent.py --model ollama:qwen2.5vl --execute             # local model, no key
    python live_agent.py --model "cmd:claude -p"                        # Claude Code CLI (text only)
    python live_agent.py --model openai:gpt-5 --once "open notepad and write a haiku"

Models: anthropic:, openai:, gemini:, ollama:, compat: (any OpenAI-compatible
server via OPENAI_BASE_URL), cmd: (any CLI reading the prompt on stdin).
Keys come from ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY.

While it runs:
  type a command   give it a new task (also takes control back after a pause)
  /pause /resume   hold or continue      /stop    end the session
  y / n            answer a confirmation for a sensitive step (send, pay, delete...)
  move the mouse   pauses the agent at once; slam it into a corner = hard stop
"""
import argparse
import asyncio
import json
import sys
from typing import Optional

from src.agent.streaming import (Action, ActionKind, DesktopExecutor, DryRunExecutor,
                                 ModelStreamingPolicy, Rule, SafetyGate, ScriptedPolicy,
                                 StreamingAgentLoop, SyntheticFrameSource, is_vision,
                                 make_complete, solid_thumb)


def demo_policy() -> ScriptedPolicy:
    """Offline stand-in for a model, so the plumbing can be tried with no key."""
    return ScriptedPolicy([
        Rule(r"\bnotepad\b", [Action(ActionKind.LAUNCH, {"name": "notepad"}, "open notepad"),
                              Action(ActionKind.WAIT, {"seconds": 0.5}, "let it open")]),
        Rule(r"\b(write|type) (.+)", [Action(ActionKind.TYPE, {"text": "hello from the agent"},
                                             "type the text")], require_final=True),
        Rule(r"\bsave\b", [Action(ActionKind.KEY, {"key": "ctrl+s"}, "save")]),
    ])


class Terminal:
    """One stdin reader for both commands and y/N confirmations."""

    def __init__(self):
        self.pending: Optional[asyncio.Future] = None

    async def confirm(self, action: Action, reason: str) -> bool:
        self.pending = asyncio.get_running_loop().create_future()
        print(f"\n  ⚠ CONFIRM {action.kind.value} {json.dumps(action.params)}\n"
              f"    why: {reason}\n    allow? [y/N] ", end="", flush=True)
        try:
            return await self.pending
        finally:
            self.pending = None

    async def read_commands(self, loop: StreamingAgentLoop) -> None:
        print("> ", end="", flush=True)
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:                       # EOF
                loop.interrupt("stdin closed")
                return
            text = line.strip()
            if self.pending and not self.pending.done():
                self.pending.set_result(text.lower() in ("y", "yes"))
                continue
            if text in ("/stop", "/quit", "/exit"):
                loop.interrupt("user stopped")
                return
            if text == "/pause":
                loop.pause("user")
            elif text == "/resume":
                loop.resume()
            elif text:
                loop.feed(text, final=True)


def print_event(ev) -> None:
    t, d = ev.type.value, ev.data
    if t in ("frame", "instruction", "started", "finished"):
        return
    if t == "action_result":
        if d["kind"] == "done":
            return
        print(f"  [{d['status']:>9}] {d['kind']} {json.dumps(d['params'])} "
              f"({d['latency_ms']} ms) {d['detail'][:70]}")
    elif t == "planned":
        print(f"  plan: {d['kind']} {json.dumps(d['params'])}  # {d['rationale']}")
    elif t == "turn_done":
        print(f"  ✓ done: {d['summary'] or d['instruction']}\n> ", end="", flush=True)
    elif t == "human_override":
        print("  ✋ you moved the mouse: agent paused. Type a command or /resume.")
    elif t in ("paused", "resumed", "interrupted", "error"):
        print(f"  ** {t} {d if d else ''}")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="provider:model, e.g. anthropic:claude-sonnet-5-5")
    ap.add_argument("--demo", action="store_true", help="no model: scripted offline demo")
    ap.add_argument("--execute", action="store_true", help="really move the mouse / type")
    ap.add_argument("--no-screen", action="store_true", help="don't capture the real screen")
    ap.add_argument("--once", metavar="TASK", help="run one task and exit")
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--max-actions", type=int, default=60, help="per task")
    ap.add_argument("--no-kernel", action="store_true", help="skip SecurityKernel (not advised)")
    args = ap.parse_args()
    if not args.model and not args.demo:
        ap.error("pass --model provider:model (or --demo)")

    if args.no_screen or args.demo:
        source = SyntheticFrameSource([solid_thumb(30)])
    else:
        from src.agent.streaming import ScreenFrameSource
        source = ScreenFrameSource(encode_full=is_vision(args.model))

    if args.demo:
        policy = demo_policy()
    else:
        policy = ModelStreamingPolicy(make_complete(args.model),
                                      send_images=is_vision(args.model))
    kernel = None
    if not args.no_kernel:
        from src.agent.security.security_kernel import SecurityKernel
        kernel = SecurityKernel()

    term = Terminal()
    loop = StreamingAgentLoop(
        source, policy,
        executor=DesktopExecutor() if args.execute else DryRunExecutor(),
        gate=SafetyGate(kernel), confirm=term.confirm, fps=args.fps,
        max_actions=args.max_actions, on_event=print_event,
        persistent=not args.once, max_seconds=3600 * 8 if not args.once else 900,
        idle_timeout=20)

    print(f"[live_agent] {args.model or 'demo'} · "
          f"{'EXECUTING on this computer' if args.execute else 'dry run (add --execute to act)'}")
    if args.once:
        reader = asyncio.create_task(term.read_commands(loop))  # for confirmations
        summary = await loop.run(args.once)
        reader.cancel()
    else:
        print("Type what you want done. /stop to quit.")
        reader = asyncio.create_task(term.read_commands(loop))
        summary = await loop.run()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
