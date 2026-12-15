"""
live_agent.py — run the streaming computer-use loop.

Dry run by default: actions are printed, nothing touches your mouse/keyboard.

    # offline demo, no display or API key needed
    python live_agent.py --demo "open the browser and search for flights"

    # watch the real screen, let a vision model plan, still dry run
    ANTHROPIC_API_KEY=... python live_agent.py --screen "open notepad and type hello"

    # actually drive the desktop (needs a display, pyautogui, mss, pillow)
    python live_agent.py --screen --execute "open notepad and type hello"

The instruction is fed word by word (--words-per-sec) so you can see the agent
start before the sentence is finished. Sensitive steps ask for y/N on the
terminal. Move the mouse yourself at any time to pause the agent; slam it
into a screen corner to trigger pyautogui's failsafe.
"""
import argparse
import asyncio
import json
import os
import sys

from src.agent.streaming import (Action, ActionKind, DesktopExecutor, DryRunExecutor,
                                 ModelStreamingPolicy, Rule, SafetyGate, ScriptedPolicy,
                                 StreamingAgentLoop, SyntheticFrameSource,
                                 anthropic_vision_complete, router_complete, solid_thumb)


def demo_policy() -> ScriptedPolicy:
    return ScriptedPolicy([
        Rule(r"\bopen\b.*\bbrowser\b", [
            Action(ActionKind.KEY, {"key": "win"}, "open start menu"),
            Action(ActionKind.TYPE, {"text": "chrome"}, "search for the browser"),
            Action(ActionKind.KEY, {"key": "enter"}, "launch it"),
            Action(ActionKind.WAIT, {"seconds": 0.5}, "let it open"),
        ]),
        Rule(r"\bsearch for (.+)", [
            Action(ActionKind.CLICK, {"x": 640, "y": 60}, "focus address bar"),
        ], require_final=True),
    ])


def model_policy(send_images: bool) -> ModelStreamingPolicy:
    if os.environ.get("ANTHROPIC_API_KEY"):
        from anthropic import AsyncAnthropic
        model = os.environ.get("LIVE_AGENT_MODEL", "claude-sonnet-5-5")
        return ModelStreamingPolicy(anthropic_vision_complete(AsyncAnthropic(), model),
                                    send_images=send_images)
    from src.agent.llm_router import LLMRouter
    print("[live_agent] no ANTHROPIC_API_KEY: using LLMRouter (text-only frame summaries)")
    return ModelStreamingPolicy(router_complete(LLMRouter.from_env()), send_images=False)


async def ask_terminal(action: Action, reason: str) -> bool:
    prompt = f"\n  ⚠ confirm {action.kind.value} {action.params} — {reason}? [y/N] "
    answer = await asyncio.to_thread(input, prompt)
    return answer.strip().lower() in ("y", "yes")


def print_event(ev) -> None:
    t, d = ev.type.value, ev.data
    if t == "frame":
        return
    if t == "action_result":
        print(f"  [{d['status']:>9}] {d['kind']} {json.dumps(d['params'])} "
              f"({d['latency_ms']} ms) {d['detail'][:60]}")
    elif t == "instruction":
        print(f"  heard: {d['text']!r}{' (final)' if d['final'] else ' …'}")
    elif t == "planned":
        print(f"  plan:  {d['kind']} {json.dumps(d['params'])}  # {d['rationale']}")
    elif t in ("human_override", "paused", "interrupted", "error", "confirm_required"):
        print(f"  ** {t}: {d}")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruction")
    ap.add_argument("--demo", action="store_true", help="scripted policy + synthetic screen")
    ap.add_argument("--screen", action="store_true", help="capture the real screen")
    ap.add_argument("--execute", action="store_true", help="really move the mouse / type")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--words-per-sec", type=float, default=4)
    ap.add_argument("--no-kernel", action="store_true", help="skip SecurityKernel (not advised)")
    args = ap.parse_args()

    if args.screen:
        from src.agent.streaming import ScreenFrameSource
        source = ScreenFrameSource(encode_full=not args.demo)
    else:
        source = SyntheticFrameSource([solid_thumb(30)])

    policy = demo_policy() if args.demo else model_policy(send_images=args.screen)
    executor = DesktopExecutor() if args.execute else DryRunExecutor()
    kernel = None
    if not args.no_kernel:
        from src.agent.security.security_kernel import SecurityKernel
        kernel = SecurityKernel()

    loop = StreamingAgentLoop(source, policy, executor=executor, gate=SafetyGate(kernel),
                              confirm=ask_terminal, fps=args.fps, on_event=print_event)

    async def speak():
        for word in args.instruction.split():
            yield word
            await asyncio.sleep(1 / max(args.words_per_sec, 0.1))

    print(f"[live_agent] {'EXECUTING' if args.execute else 'dry run'} · "
          f"{'real screen' if args.screen else 'synthetic screen'} · {args.fps} fps")
    summary = await loop.run(speak())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
