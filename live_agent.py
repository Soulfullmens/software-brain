"""
live_agent.py — let any AI model operate your computer.

Start a session, then type (or say) what you want done, one command after
another. Dry run by default: actions are printed, nothing touches your PC.

    python live_agent.py --model claude-code:haiku                 # your Claude subscription
    python live_agent.py --model claude-code:haiku --execute --voice
    python live_agent.py --model anthropic:claude-sonnet-5-5       # API key instead
    python live_agent.py --model openai:gpt-5 --execute
    python live_agent.py --model ollama:qwen2.5vl --execute        # local model, no key
    python live_agent.py --model claude-code --once "open notepad and write a haiku"

Models: claude-code[:model] (the `claude` CLI, logged in with your subscription),
anthropic:, openai:, gemini:, ollama:, compat: (OPENAI_BASE_URL), cmd: (any CLI).
For speed use a fast model (claude-code:haiku). Simple commands ("open notepad",
"press ctrl+s", "undo", "scroll down") run instantly with no model call.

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

from src.agent.streaming import (SYSTEM_PROMPT, Action, ActionKind, DesktopExecutor,
                                 DryRunExecutor, InstantPolicy, Rule, SafetyGate,
                                 ScriptedPolicy, StreamingAgentLoop, SyntheticFrameSource,
                                 make_model, solid_thumb)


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
    ap.add_argument("--voice", action="store_true", help="talk to it (faster-whisper + mic)")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--image-width", type=int, default=1280,
                    help="screenshot width sent to the model (smaller = faster)")
    ap.add_argument("--no-instant", action="store_true", help="send every command to the model")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--max-actions", type=int, default=60, help="per task")
    ap.add_argument("--no-kernel", action="store_true", help="skip SecurityKernel (not advised)")
    args = ap.parse_args()
    if not args.model and not args.demo:
        ap.error("pass --model provider:model (or --demo)")

    model = None if args.demo else make_model(args.model)
    if args.no_screen or args.demo:
        source = SyntheticFrameSource([solid_thumb(30)])
    else:
        from src.agent.streaming import ScreenFrameSource
        source = ScreenFrameSource(encode_full=model.vision, full_max_width=args.image_width)

    policy = demo_policy() if model is None else model.policy()
    if not args.no_instant:
        policy = InstantPolicy(policy)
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
    background = []
    if model is not None and model.session is not None:
        print("[live_agent] starting Claude Code…")
        await model.session.warm_up(SYSTEM_PROMPT)    # first command then answers at once
    if args.voice:
        from src.agent.streaming.voice import FasterWhisperTranscriber, VoiceListener, run_microphone
        print(f"[live_agent] loading speech model {args.whisper_model}…")
        listener = VoiceListener(loop, FasterWhisperTranscriber(args.whisper_model))
        background.append(asyncio.create_task(run_microphone(listener)))
        print("[live_agent] listening: just talk. Say 'stop' to pause.")
    background.append(asyncio.create_task(term.read_commands(loop)))  # commands + confirmations
    try:
        if args.once:
            summary = await loop.run(args.once)
        else:
            print("Type what you want done. /stop to quit.")
            summary = await loop.run()
    finally:
        for t in background:
            t.cancel()
        if model is not None:
            await model.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
