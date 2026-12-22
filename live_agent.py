"""
live_agent.py — let AI models operate your computer, cheaply and safely.

Start a session, then type (or say) what you want done, one command after
another. Dry run by default: actions are printed, nothing touches your PC.

    # cheap model for simple steps, strong model for hard tasks (auto-switching)
    python live_agent.py --fast claude-code:haiku --strong claude-code:opus
    python live_agent.py --fast gemini:gemini-flash-latest --strong anthropic:claude-opus-5-5 --execute
    python live_agent.py --fast ollama:qwen2.5vl --strong claude-code:sonnet --voice --execute
    python live_agent.py --model claude-code:haiku          # one model for everything
    python live_agent.py --fast claude-code:haiku --strong claude-code:opus --camera --voice
                         # point at something and say "make that red"; open palm = pause

Models: claude-code[:haiku|sonnet|opus] (your Claude subscription via the `claude`
CLI), anthropic:, openai:, gemini:, ollama:, compat: (OPENAI_BASE_URL), cmd:.

How it saves tokens: simple commands ("open notepad", "press ctrl+s", "undo") and
remembered skills run with no model call; most steps go to the cheap model with a
smaller screenshot; it zooms only when it needs detail; the strong model is used
only when the task needs it. It learns from every task which model was needed.

While it runs:
  type a command        give it a new task (also takes control back after a pause)
  /mode auto|fast|strong   pick models automatically, or pin one
  /fast <spec>  /strong <spec>   swap a model, e.g. /fast gemini:gemini-flash-latest
  /usage                tokens used so far     /pause /resume /stop
  y / n                 answer a confirmation for a sensitive step
  move the mouse        pauses the agent at once; slam it into a corner = hard stop
  Esc Esc               (with --execute) press Esc twice within a second: stop now
"""
import argparse
import asyncio
import json
import sys
from typing import Optional

import os
import time

from src.agent.streaming import (SYSTEM_PROMPT, Action, ActionKind, DesktopExecutor,
                                 DryRunExecutor, Experience, InstantPolicy, Rule, SafetyGate,
                                 ScriptedPolicy, StreamingAgentLoop, SyntheticFrameSource,
                                 TieredPolicy, make_model, solid_thumb)
from src.agent.streaming.assistant import Assistant
from src.agent.streaming.killswitch import EscKillSwitch, is_agent_esc
from src.agent.streaming.knowledge import Knowledge
from src.agent.streaming.ownwindow import OwnTerminal, make_dpi_aware

NOTES_PATH = ""             # set from --notes; where `note` actions are saved
FAST_IMAGE_WIDTH = 1024     # cheap tier: smaller screenshots (~40% fewer image tokens)
STRONG_IMAGE_WIDTH = 1366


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
    """One stdin reader for commands, model switching and y/N confirmations."""

    def __init__(self, session=None):
        self.pending: Optional[asyncio.Future] = None
        self.pending_text = False       # waiting for a typed answer, not y/N
        self.session = session          # Session, for /mode /fast /strong /usage

    async def ask(self, question: str, timeout: float = 600) -> str:
        """The agent asks you something only you know (answered once, remembered)."""
        self.pending = asyncio.get_running_loop().create_future()
        self.pending_text = True
        print(f"\n  ❓ the agent asks: {question}\n    your answer (Enter to skip): ",
              end="", flush=True)
        try:
            return await asyncio.wait_for(self.pending, timeout)
        except asyncio.TimeoutError:
            print("\n    (no answer; the agent will carry on without it)")
            return ""
        finally:
            self.pending, self.pending_text = None, False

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
                self.pending.set_result(text if self.pending_text
                                        else text.lower() in ("y", "yes"))
                continue
            if text in ("/stop", "/quit", "/exit"):
                loop.interrupt("user stopped")
                return
            try:
                if text == "/pause":
                    loop.pause("user")
                elif text == "/resume":
                    loop.resume()
                elif text.startswith("/") and self.session is not None:
                    print(await self.session.command(text))
                elif text:
                    loop.feed(text, final=True)
            except Exception as e:
                print(f"  ** {e}")


class Session:
    """Owns the models; lets the user switch them while the agent runs."""

    def __init__(self, router: Optional[TieredPolicy], handles: dict, dry_run: bool = True):
        self.router = router
        self.handles = handles          # tier -> ModelHandle
        self.dry_run = dry_run
        self.extra_handles: list = []    # e.g. a dedicated planner

    def build(self, tier: str, spec: str):
        old = self.handles.get(tier)
        h = make_model(spec)
        policy = h.policy(image_max_width=FAST_IMAGE_WIDTH if tier == "fast"
                          else STRONG_IMAGE_WIDTH, name=f"{tier}:{spec}",
                          dry_run=self.dry_run)
        self.handles[tier] = h
        return policy, old

    async def command(self, text: str) -> str:
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        if self.router is None:
            return "  (no models in demo mode)"
        if cmd == "/mode":
            self.router.set_mode(arg or "auto")
            return f"  mode: {self.router.mode}"
        if cmd in ("/fast", "/strong"):
            tier = cmd[1:]
            if not arg:
                return f"  {tier}: {self.handles[tier].spec}"
            policy, old = self.build(tier, arg)
            self.router.set_model(tier, policy)
            if old is not None and old is not self.handles.get("fast" if tier == "strong" else "strong"):
                await old.close()
            return f"  {tier} model is now {arg}"
        if cmd == "/usage":
            return "  " + json.dumps(self.router.usage())
        return "  commands: /mode auto|fast|strong, /fast <spec>, /strong <spec>, /usage"

    async def close(self) -> None:
        seen = set()
        for h in list(self.handles.values()) + self.extra_handles:
            if id(h) not in seen:
                seen.add(id(h))
                await h.close()


def save_note(text: str) -> None:
    """Show a learned point and append it to the notes file."""
    text = text.strip()
    if not text:
        return
    print(f"  📝 note: {text}")
    if not NOTES_PATH:
        return
    try:
        os.makedirs(os.path.dirname(NOTES_PATH), exist_ok=True)
        with open(NOTES_PATH, "a", encoding="utf-8") as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {text}\n")
    except OSError as e:
        print(f"  (could not save note: {e})")


def print_event(ev) -> None:
    t, d = ev.type.value, ev.data
    if t in ("frame", "instruction", "started", "finished"):
        return
    if t == "action_result":
        if d["kind"] == "done":
            return
        if d["kind"] == "note":
            save_note(str(d["params"].get("text", "")))
            return
        status = d["status"]
        if status == "executed" and d.get("dry_run"):
            status = "dry run"          # shown only: nothing was clicked or typed
        print(f"  [{status:>9}] {d['kind']} {json.dumps(d['params'])} "
              f"({d['latency_ms']} ms) {d['detail'][:70]}")
    elif t == "planned":
        print(f"  plan: {d['kind']} {json.dumps(d['params'])}  # {d['rationale']}")
    elif t == "turn_done":
        mark = "✓ done" if d.get("success", True) else "✗ stopped"
        print(f"  {mark}: {d['summary'] or d['instruction']}\n> ", end="", flush=True)
    elif t == "error" and d.get("fatal"):
        print(f"  ✗ {d['error']}")
    elif t == "human_override":
        print("  ✋ you moved the mouse: agent paused. Type a command or /resume.")
    elif t in ("paused", "resumed", "interrupted", "error"):
        print(f"  ** {t} {d if d else ''}")


async def main() -> int:
    # Before anything else: this terminal is the window in front right now.
    # Remember it so the agent never types or clicks in its own console.
    make_dpi_aware()
    own_terminal = OwnTerminal.capture()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", help="cheap model for simple steps, e.g. claude-code:haiku")
    ap.add_argument("--strong", help="strong model for hard tasks, e.g. claude-code:opus")
    ap.add_argument("--model", help="one model for everything (same as --fast X --strong X)")
    ap.add_argument("--mode", default="auto", choices=TieredPolicy.MODES)
    ap.add_argument("--demo", action="store_true", help="no model: scripted offline demo")
    ap.add_argument("--doctor", action="store_true", help="check this computer's setup and exit")
    ap.add_argument("--ping", action="store_true", help="with --doctor: also test the claude login")
    ap.add_argument("--execute", action="store_true", help="really move the mouse / type")
    ap.add_argument("--no-screen", action="store_true", help="don't capture the real screen")
    ap.add_argument("--once", metavar="TASK", help="run one task and exit")
    ap.add_argument("--voice", action="store_true", help="talk to it (faster-whisper + mic)")
    ap.add_argument("--whisper-model", default="base.en",
                    help="on-device speech model (see --speech-models)")
    ap.add_argument("--speech-models", action="store_true",
                    help="list on-device speech models and which are installed")
    ap.add_argument("--install-speech-model", metavar="NAME")
    ap.add_argument("--remove-speech-model", metavar="NAME")
    ap.add_argument("--listen", choices=("push", "wake", "always"),
                    help="with --voice: push = hold Ctrl+Space to talk (default when available), "
                         "wake = start with 'hey brain', always = any request-like speech")
    ap.add_argument("--ptt-key", default="ctrl+space", help="push-to-talk keys, e.g. ctrl+space, f8")
    ap.add_argument("--voice-language", default="en",
                    help="the language you speak: en, hi, ur, ar, es, fr… or 'auto'")
    ap.add_argument("--speak", action="store_true",
                    help="say answers out loud (your computer's own voice, offline)")
    ap.add_argument("--guide", action="store_true",
                    help="guide mode: it points and explains on screen, and never clicks")
    ap.add_argument("--live", metavar="SPEC",
                    help="realtime voice + screen model, e.g. gemini-live:gemini-live-1 "
                         "or openai-realtime:gpt-realtime (see src/agent/streaming/live.py)")
    ap.add_argument("--duplex", action="store_true",
                    help="Live mode with headphones: talk over the model (no echo muting)")
    ap.add_argument("--think", choices=["auto", "off"], default="auto",
                    help="auto: the strong model plans hard tasks first and good plans are "
                         "reused (default); off: no planning")
    ap.add_argument("--strong-effort", choices=["low", "medium", "high", "xhigh", "max"],
                    default="high", help="how hard a claude-code strong model thinks (default high)")
    ap.add_argument("--background", action="store_true",
                    help="act inside apps without moving your mouse (Windows)")
    ap.add_argument("--private", metavar="APP",
                    help="capture only the window whose title contains APP, e.g. --private Notepad")
    ap.add_argument("--no-a11y", action="store_true",
                    help="don't read the app's buttons and fields (screenshots only)")
    ap.add_argument("--login", choices=["chatgpt"],
                    help="sign in once, e.g. --login chatgpt to use your ChatGPT plan (chatgpt:)")
    ap.add_argument("--camera", action="store_true",
                    help="webcam hand tracking: point at things, open palm = pause")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true",
                    help="point at the 4 screen corners to calibrate pointing")
    ap.add_argument("--air-mouse", action="store_true",
                    help="with --camera: pinch to click where you point")
    ap.add_argument("--no-show", action="store_true",
                    help="don't show the live panel and click marker on screen")
    ap.add_argument("--no-instant", action="store_true", help="send every command to a model")
    ap.add_argument("--token-budget", type=int, default=60000,
                    help="max estimated input tokens per task (0 = no limit)")
    ap.add_argument("--notes", default=os.path.join(os.path.expanduser("~"),
                                                    ".software-brain", "notes.md"),
                    help="where things the agent learns (note actions) are saved ('' = off)")
    ap.add_argument("--resume", help="your resume (.docx, .pdf or .txt); read once and remembered")
    ap.add_argument("--advisor", help="model for ask_ai research questions, text only "
                    "(default: the --strong model), e.g. claude-code:sonnet or gemini:gemini-flash-latest")
    ap.add_argument("--memory", default=os.path.join(os.path.expanduser("~"),
                                                     ".software-brain", "experience.json"),
                    help="where learned routing + skills are stored ('' = don't learn)")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--max-actions", type=int, default=60, help="per task")
    ap.add_argument("--no-kernel", action="store_true", help="skip SecurityKernel (not advised)")
    args = ap.parse_args()
    if args.speech_models or args.install_speech_model or args.remove_speech_model:
        from src.agent.streaming import speech_models as sm
        try:
            if args.install_speech_model:
                print(f"Downloading {args.install_speech_model}… (once; it stays on this computer)")
                print("Installed at", sm.install(args.install_speech_model))
            if args.remove_speech_model:
                print("Removed." if sm.remove(args.remove_speech_model) else "It wasn't installed.")
            if args.speech_models:
                print(sm.table())
        except Exception as e:
            print(f"✗ {e}")
            return 1
        return 0
    if args.login == "chatgpt":
        from src.agent.streaming.chatgpt import login
        rc = login()
        print("Signed in. Use it with: python live_agent.py --model chatgpt:" if rc == 0
              else "Sign-in did not finish.")
        return rc
    if args.doctor:
        from src.agent.streaming.doctor import main as doctor_main
        return doctor_main(ping=args.ping)
    global NOTES_PATH
    NOTES_PATH = args.notes
    fast_spec = args.fast or args.model
    strong_spec = args.strong or args.model or fast_spec
    if not fast_spec and not args.demo:
        ap.error("pass --fast and --strong (or --model, or --demo)")

    router: Optional[TieredPolicy] = None
    session = Session(None, {}, dry_run=not args.execute)
    if args.demo:
        policy = demo_policy()
        vision = False
    else:
        fast_policy, _ = session.build("fast", fast_spec)
        if strong_spec == fast_spec:
            session.handles["strong"] = session.handles["fast"]
            strong_policy = fast_policy
        else:
            if strong_spec.startswith(("claude-code", "cc:")) and "@" not in strong_spec:
                strong_spec += f"@{args.strong_effort}"     # the strong model thinks harder
            strong_policy, _ = session.build("strong", strong_spec)
        experience = Experience(args.memory or None)
        thinker = None
        if args.think == "auto":
            from src.agent.streaming.thinking import PlaybookMemory, Thinker
            planner = session.handles["strong"]
            if planner is session.handles["fast"] and strong_spec.startswith(("claude-code", "cc:")) \
                    and "@" not in strong_spec:
                planner = make_model(f"{strong_spec}@{args.strong_effort}",
                                     warm_spare=False, pool_size=1)
                session.extra_handles.append(planner)
            pb_dir = os.path.dirname(args.memory) if args.memory else None
            thinker = Thinker(planner.complete, PlaybookMemory(
                os.path.join(pb_dir, "playbooks.json") if pb_dir else None))
        router = TieredPolicy(fast_policy, strong_policy, experience=experience, mode=args.mode,
                              token_budget=args.token_budget or None, thinker=thinker,
                              on_switch=lambda tier, why: print(f"  ⇄ using {tier} model ({why})"))
        session.router = router
        policy = router
        vision = session.handles["fast"].vision or session.handles["strong"].vision
    if not args.no_instant:
        policy = InstantPolicy(policy)

    from src.agent.streaming.a11y import (A11yBackend, A11yExecutor, PrivateExecutor,
                                          PrivateWindow, make_backend)
    backend = A11yBackend() if (args.no_a11y or args.demo or args.no_screen) else make_backend()
    private = PrivateWindow(args.private, backend.window_rect) if args.private else None
    if args.no_screen or args.demo:
        source = SyntheticFrameSource([solid_thumb(30)])
    else:
        from src.agent.streaming import ScreenFrameSource
        source = ScreenFrameSource(encode_full=vision, full_max_width=STRONG_IMAGE_WIDTH,
                                   region_fn=private.region if private else None)

    if args.guide:
        from src.agent.streaming import GuideExecutor
        executor = GuideExecutor()
    else:
        executor = DesktopExecutor() if args.execute else DryRunExecutor()
    if args.background and not backend.can_background:
        print("[live_agent] (Background mode needs Windows for now; using the real mouse)")
    executor = A11yExecutor(executor, backend, background=args.background and backend.can_background,
                            dry_run=not args.execute or args.guide)
    if private is not None:
        executor = PrivateExecutor(executor, private)
        print(f"[live_agent] Private mode: only the '{args.private}' window is captured")
    kernel = None
    if not args.no_kernel:
        from src.agent.security.security_kernel import SecurityKernel
        kernel = SecurityKernel()
    title_fn = getattr(executor, "window_title", None)
    if not own_terminal.known and title_fn is not None:
        own_terminal = OwnTerminal.capture(title_fn)
    gate = SafetyGate(kernel, window_title=title_fn,
                      own_terminal=own_terminal if own_terminal.known else None)

    overlay = None
    if not (args.no_screen or args.demo or args.no_show):
        from src.agent.streaming.overlay import Overlay
        overlay = Overlay()
        if not overlay.start():
            print("[live_agent] (live panel unavailable: tkinter or display missing)")
            overlay = None

    killswitch = None
    speaker = None
    if args.speak:
        from src.agent.streaming.speaker import Speaker
        speaker = Speaker()
        if not speaker.available:
            print("[live_agent] (--speak: no speech voice found; Linux: sudo apt install espeak-ng)")
            speaker = None

    def on_event(ev) -> None:
        if speaker is not None:
            t, d = ev.type.value, ev.data
            if t == "turn_done" and d.get("summary"):
                speaker.say(str(d["summary"]))
            elif t == "confirm_required":
                speaker.say("I need your yes or no in the terminal.")
            elif t == "action_result" and d.get("kind") == "note" and args.guide:
                speaker.say(str((d.get("params") or {}).get("text", "")))
        if (killswitch is not None and ev.type.value == "action_started"
                and is_agent_esc(str(ev.data.get("kind", "")), ev.data.get("params") or {})):
            killswitch.agent_pressing()      # the agent's own Esc must not count
        print_event(ev)
        if overlay is not None:
            overlay.on_event(ev)

    term = Terminal(session)

    # What the agent knows about you and has learned, kept in ~/.software-brain.
    home = os.path.dirname(args.memory) if args.memory else \
        os.path.join(os.path.expanduser("~"), ".software-brain")
    knowledge = Knowledge.open(home)
    if args.resume:
        if knowledge.set_resume(args.resume):
            print(f"[live_agent] resume loaded: {knowledge.resume_path} "
                  f"({len(knowledge.resume_text)} characters)")
        else:
            print(f"[live_agent] could not read {args.resume!r} (for .docx: pip install "
                  f"python-docx; for .pdf: pip install pypdf)")
    advisor_handle = None
    advisor_spec = args.advisor or strong_spec
    if advisor_spec and not args.demo:
        # Its own model handle: research questions must not mix into the
        # agent's running conversation with the screen.
        advisor_handle = make_model(advisor_spec, **({"warm_spare": False, "pool_size": 1}
                                                     if advisor_spec.startswith("claude-code")
                                                     else {}))
    assistant = Assistant(knowledge, ask_user=term.ask,
                          advisor=advisor_handle.complete if advisor_handle else None,
                          dry_run=not args.execute)
    background = []
    loop = StreamingAgentLoop(
        source, policy, executor=executor, gate=gate, confirm=term.confirm, fps=args.fps,
        max_actions=args.max_actions, on_event=on_event,
        preview_delay=0.35 if overlay is not None else 0.0,
        assistant=assistant,
        persistent=not args.once, max_seconds=3600 * 8 if not args.once else 900,
        idle_timeout=20)
    if overlay is not None:
        from src.agent.streaming.overlay import PROMPT_NOTE
        loop.memo["overlay"] = PROMPT_NOTE      # in case capture exclusion isn't supported
    if args.guide:
        from src.agent.streaming.guide import GUIDE_NOTE
        loop.memo["mode"] = GUIDE_NOTE

    if backend.available:
        background.append(asyncio.create_task(refresh_elements(loop, backend, private)))
    names = "demo" if args.demo else (fast_spec if fast_spec == strong_spec
                                      else f"fast={fast_spec} strong={strong_spec} mode={args.mode}")
    print(f"[live_agent] {names} · "
          f"{'EXECUTING on this computer' if args.execute else 'dry run (add --execute to act)'}")
    for h in {id(h): h for h in session.handles.values()}.values():
        if h.session is not None:
            print(f"[live_agent] starting Claude Code ({h.spec})…")
            await h.session.warm_up(SYSTEM_PROMPT)
    if args.voice and not args.live:
        background.append(asyncio.create_task(start_voice(args, loop, session, speaker)))
    if args.live:
        background.append(asyncio.create_task(start_live(args, loop, source, executor, gate,
                                                         term.confirm)))
    if args.camera:
        from src.agent.streaming.gestures import (Calibrator, GestureController,
                                                  PointerMapper, run_camera)
        cam_file = os.path.join(os.path.expanduser("~"), ".software-brain", "camera.json")
        sw, sh = source.width or 1920, source.height or 1080
        mapper = PointerMapper.load(cam_file, sw, sh)
        calibrator = None
        if args.calibrate or mapper.h is None:
            calibrator = Calibrator()
            print("[live_agent] calibration: point at each screen corner and hold still "
                  "for a second. Start with the top-left.")
        controller = GestureController(
            loop, mapper, air_mouse=args.air_mouse,
            on_gesture=lambda name, d: print(f"  ✋ gesture: {name} {d if d else ''}"))
        background.append(asyncio.create_task(run_camera(
            controller, args.camera_index, calibrator=calibrator,
            on_calibrated=lambda: (mapper.save(cam_file),
                                   print("  ✓ calibrated and saved")))))
        print("[live_agent] camera on: point at things and say 'click that'; "
              "open palm = pause" + ("; pinch = click" if args.air_mouse else ""))
    if args.execute:
        aloop = asyncio.get_running_loop()
        killswitch = EscKillSwitch(lambda: aloop.call_soon_threadsafe(
            lambda: (print("\n  ■ Esc twice: stopped. Type a new command or /resume."),
                     speaker.stop() if speaker else None,
                     loop.pause("Esc pressed twice"))))
        if killswitch.start():
            print("[live_agent] emergency stop: press Esc twice")
        else:
            killswitch = None
            print("[live_agent] (Esc-twice stop unavailable: pip install pynput; "
                  "moving the mouse still stops it)")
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
        if overlay is not None:
            overlay.close()
        if killswitch is not None:
            killswitch.stop()
        await session.close()
        if advisor_handle is not None:
            await advisor_handle.close()
    if router is not None:
        summary["model_usage"] = router.usage()
    print(json.dumps(summary, indent=2))
    return 0


async def start_voice(args, loop, session, speaker) -> None:
    """Microphone -> local speech-to-text -> the agent, in the chosen listen mode."""
    from src.agent.streaming.voice import FasterWhisperTranscriber, VoiceListener, run_microphone
    lang = None if args.voice_language == "auto" else args.voice_language
    translate = lang != "en"            # any language in, English requests out
    print(f"[live_agent] loading speech model {args.whisper_model}…")
    transcriber = await asyncio.to_thread(FasterWhisperTranscriber, args.whisper_model,
                                          language=lang, translate=translate)
    mode = args.listen
    ptt = None
    if mode in (None, "push"):
        from src.agent.streaming.pushtotalk import PushToTalk
        holder = {}
        aio = asyncio.get_running_loop()
        ptt = PushToTalk(lambda down: aio.call_soon_threadsafe(holder["l"].set_talking, down),
                         combo=args.ptt_key)
        if ptt.start():
            mode = "push"
        else:
            if mode == "push":
                print("[live_agent] (push-to-talk needs: pip install pynput) using the wake word")
            ptt, mode = None, "wake"

    addressee = None
    fast = session.handles.get("fast")
    if mode == "always" and fast is not None:
        async def addressee(text: str) -> bool:      # "is this speech meant for me?"
            reply = await fast.complete(
                "You decide if speech picked up by a microphone is a request to a computer "
                "assistant. Answer only yes or no.", f"Speech: {text!r}", None)
            return reply.strip().lower().startswith("y")

    def heard(text: str, accepted: bool) -> None:
        print(f"  🎙 {'heard' if accepted else 'ignored (not for me)'}: {text}")

    listener = VoiceListener(loop, transcriber, mode=mode, addressee=addressee,
                             on_speech_start=speaker.stop if speaker else None,
                             mute_while=(lambda: speaker.speaking) if speaker else None,
                             on_heard=heard)
    if ptt is not None:
        holder["l"] = listener
    how = {"push": f"hold {args.ptt_key} and talk", "wake": "say 'hey brain' and then your request",
           "always": "just talk (room chatter is ignored)"}[mode]
    print(f"[live_agent] listening ({args.voice_language}): {how}. Say 'stop' to pause.")
    try:
        await run_microphone(listener)
    finally:
        if ptt is not None:
            ptt.stop()


async def refresh_elements(loop, backend, private=None, every: float = 1.0) -> None:
    """Keeps the list of the front app's buttons and fields fresh for the model."""
    from src.agent.streaming.a11y import summarize
    last, ticks = None, 0
    while True:
        ticks += 1
        try:
            if private is not None and not private.front:
                loop.memo["a11y"], last = "", None          # Private mode: app not in front
            else:
                title = await asyncio.to_thread(backend.foreground_title)
                if title != last or ticks % 5 == 0:         # new window, or every 5 s
                    els = await asyncio.to_thread(backend.elements)
                    loop.memo["a11y"], last = summarize(els, title), title
        except Exception:
            pass
        await asyncio.sleep(every)


async def start_live(args, loop, source, executor, gate, confirm) -> None:
    """Live mode: one realtime model hears you, sees the screen and acts as you talk."""
    from src.agent.streaming.live import (AudioPlayer, LiveSession, WebSocketTransport,
                                          make_provider, run_live)
    try:
        provider = make_provider(args.live)
        transport = await WebSocketTransport(provider.url(), provider.headers()).connect()
        duplex_model = getattr(provider, "full_duplex", False) and "duplex" in args.live
        player = AudioPlayer(provider.out_rate, max_seconds=1.5 if duplex_model else 0.0)
    except Exception as e:
        print(f"  ✗ Live mode could not start: {e}")
        return
    live = LiveSession(provider, transport, source, executor, gate, confirm,
                       dry_run=not args.execute,
                       task=lambda text: loop.feed(text, final=True, replace=True),
                       play=player.play, stop_audio=player.clear,
                       paused=lambda: loop.paused, duplex=args.duplex or duplex_model)
    print(f"[live_agent] Live mode on ({provider.name}): just talk. Your voice and screen "
          f"stream to {provider.name} while it's on."
          + (" Full duplex: use headphones so it doesn't hear itself." if (args.duplex or duplex_model)
             else " The mic mutes while it speaks (use --duplex with headphones)."))
    try:
        await run_live(live)
    except Exception as e:
        print(f"  ✗ Live mode stopped: {e}")
    finally:
        player.close()
        print(f"[live_agent] Live mode off · {live.stats}")


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\n[live_agent] stopped.")
        sys.exit(130)
