"""
mcp_server.py — let other AI agents (Claude Code, Cursor, Claude Desktop, Codex…)
see the screen and use the computer through Software Brain's safety gate.

Speaks the Model Context Protocol over stdio (newline-delimited JSON-RPC 2.0),
with no SDK dependency. Tools:

  see_screen   screenshot of the screen (JPEG) and the focused window
  do_actions   run actions (click, type, key, scroll, drag, launch…) in order
  run_task     hand a whole task to Software Brain's own agent loop (needs --model)

Safe by default:
  * Dry run unless the server was started with --execute.
  * Every input action passes the same SafetyGate as live_agent.py (SecurityKernel,
    own-terminal block, password/banking/download windows).
  * Sensitive actions (send, pay, delete, submit, secrets…) are NEVER done through
    MCP: there is no human at this end to say yes, and the calling agent must not
    approve its own actions. They come back as "needs the user".
  * Moving the mouse still stops the desktop; pyautogui FAILSAFE stays on.

Run:  python mcp_server.py [--execute] [--model claude-code:haiku]
Add to Claude Code:  claude mcp add software-brain -- python /path/to/mcp_server.py
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from typing import Any, Callable, Dict, List, Optional

from .events import INPUT_KINDS, Action, ActionKind
from .executor import ActionExecutor, DryRunExecutor
from .frames import FrameSource
from .safety import SafetyGate

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "software-brain", "version": "0.1.0"}

# Kinds another agent may ask for. Helper kinds (ask_user, resume files…) stay
# inside live_agent.py, where a person is at the keyboard.
ALLOWED_KINDS = sorted(k.value for k in INPUT_KINDS | {ActionKind.WAIT})

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "see_screen",
        "description": (
            "Take a screenshot of the user's screen. Returns a JPEG and the focused "
            "window's title. Coordinates you pass to do_actions are pixels IN THIS "
            "SCREENSHOT; the server scales them to the real screen."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_width": {"type": "integer", "minimum": 320, "maximum": 2560,
                              "description": "Downscale to this width (default 1366)."},
            },
        },
    },
    {
        "name": "do_actions",
        "description": (
            "Run mouse/keyboard actions in order, through Software Brain's safety gate. "
            "Kinds: click {x,y,button}, double_click {x,y}, drag {x,y,to_x,to_y}, "
            "move {x,y}, type {text}, key {key, e.g. 'ctrl+s'}, scroll {amount, "
            "direction}, launch {name}, wait {seconds}. Stops at the first action that "
            "is blocked or needs the user. Sensitive steps (send, pay, delete, submit, "
            "passwords) are never done here: ask the user to do that step themselves. "
            "Call see_screen first so coordinates match."),
        "inputSchema": {
            "type": "object",
            "required": ["actions"],
            "properties": {
                "actions": {
                    "type": "array", "minItems": 1, "maxItems": 20,
                    "items": {
                        "type": "object", "required": ["kind"],
                        "properties": {
                            "kind": {"type": "string", "enum": ALLOWED_KINDS},
                            "params": {"type": "object"},
                            "rationale": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "run_task",
        "description": (
            "Hand a whole task in plain words (e.g. 'open notepad and write a "
            "shopping list') to Software Brain's own streaming agent, which watches "
            "the screen and acts until done. Only available when the server was "
            "started with --model. Sensitive steps are refused, not done."),
        "inputSchema": {
            "type": "object", "required": ["task"],
            "properties": {
                "task": {"type": "string", "minLength": 1},
                "max_actions": {"type": "integer", "minimum": 1, "maximum": 100},
            },
        },
    },
]

SCREENSHOT_MAX_WIDTH = 1366
# Real stdout, kept for protocol messages only (main() points sys.stdout at stderr
# so a stray print() anywhere in the codebase can't corrupt the JSON-RPC stream).
PROTOCOL_OUT = None


class ToolError(Exception):
    """A problem the calling agent should see as a tool result, not a crash."""


class MCPComputer:
    """The tools, independent of the JSON-RPC transport (so tests can call them)."""

    def __init__(self, source: Optional[FrameSource], executor: ActionExecutor,
                 gate: SafetyGate, dry_run: bool = True,
                 task_runner: Optional[Callable[[str, int], Any]] = None):
        self.source = source
        self.executor = executor
        self.gate = gate
        self.dry_run = dry_run
        self.task_runner = task_runner
        # screenshot px -> screen px, from the last see_screen
        self.scale = (1.0, 1.0)

    # ── tools ──────────────────────────────────────────────────────────
    async def see_screen(self, max_width: int = SCREENSHOT_MAX_WIDTH) -> List[Dict[str, Any]]:
        if self.source is None:
            raise ToolError("no screen capture here (install mss and pillow, and run "
                            "the server on a machine with a display)")
        frame = await self.source.capture()
        if frame is None:
            raise ToolError("could not capture the screen")
        title = self._title()
        mode = "DRY RUN (actions are planned, not performed)" if self.dry_run else "LIVE"
        info = f"screen {frame.width}x{frame.height}; focused window: {title or 'unknown'}; mode: {mode}"
        if frame.render is None:
            self.scale = (1.0, 1.0)
            return [{"type": "text", "text": info + "; (no image available from this source)"}]
        jpeg, w, h = await asyncio.to_thread(frame.render, None, int(max_width))
        self.scale = (frame.width / max(1, w), frame.height / max(1, h))
        return [
            {"type": "image", "data": base64.b64encode(jpeg).decode("ascii"),
             "mimeType": "image/jpeg"},
            {"type": "text", "text": f"{info}; screenshot {w}x{h}: use these coordinates"},
        ]

    async def do_actions(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not actions:
            raise ToolError("actions is empty")
        lines = []
        for i, raw in enumerate(actions, 1):
            action = self._action(raw)
            label = f"{i}. {action.kind.value} {json.dumps(action.params)}"
            if action.kind == ActionKind.WAIT:
                await asyncio.sleep(min(float(action.params.get("seconds", 1)), 10.0))
                lines.append(f"{label}: waited")
                continue
            decision = await self.gate.check(action)
            if not decision.allowed:
                lines.append(f"{label}: BLOCKED ({decision.reason}). Stopped here.")
                break
            if decision.needs_confirmation:
                lines.append(f"{label}: NEEDS THE USER ({decision.reason}). Software Brain "
                             f"never does this step for another agent; ask the user to do it "
                             f"themselves. Stopped here.")
                break
            try:
                await self.executor.execute(action)
            except Exception as e:  # pragma: no cover - depends on the desktop
                lines.append(f"{label}: FAILED ({e}). Stopped here.")
                break
            lines.append(f"{label}: {'planned (dry run)' if self.dry_run else 'done'}")
        lines.append("Call see_screen to check the result.")
        return [{"type": "text", "text": "\n".join(lines)}]

    async def run_task(self, task: str, max_actions: int = 40) -> List[Dict[str, Any]]:
        if self.task_runner is None:
            raise ToolError("run_task needs a model: restart the server with --model, e.g. "
                            "--model claude-code:haiku. Or drive it yourself with "
                            "see_screen and do_actions.")
        summary = await self.task_runner(task, int(max_actions))
        return [{"type": "text", "text": json.dumps(summary, indent=2, default=str)}]

    # ── helpers ────────────────────────────────────────────────────────
    def _action(self, raw: Dict[str, Any]) -> Action:
        if not isinstance(raw, dict):
            raise ToolError("each action must be an object with a 'kind'")
        kind = str(raw.get("kind", "")).lower()
        if kind not in ALLOWED_KINDS:
            raise ToolError(f"unknown action kind {kind!r}; use one of {', '.join(ALLOWED_KINDS)}")
        params = dict(raw.get("params") or {})
        sx, sy = self.scale
        for kx, ky in (("x", "y"), ("to_x", "to_y")):
            if kx in params and ky in params:
                try:
                    params[kx] = int(round(float(params[kx]) * sx))
                    params[ky] = int(round(float(params[ky]) * sy))
                except (TypeError, ValueError):
                    raise ToolError(f"{kx}/{ky} must be numbers")
        return Action(ActionKind(kind), params, str(raw.get("rationale", ""))[:200],
                      model_params=dict(raw.get("params") or {}))

    def _title(self) -> Optional[str]:
        fn = getattr(self.executor, "window_title", None)
        try:
            return fn() if fn else None
        except Exception:
            return None

    async def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "see_screen":
                content = await self.see_screen(int(args.get("max_width") or SCREENSHOT_MAX_WIDTH))
            elif name == "do_actions":
                content = await self.do_actions(list(args.get("actions") or []))
            elif name == "run_task":
                content = await self.run_task(str(args.get("task", "")),
                                              int(args.get("max_actions") or 40))
            else:
                raise ToolError(f"unknown tool {name!r}")
            return {"content": content, "isError": False}
        except ToolError as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}


class MCPServer:
    """JSON-RPC 2.0 over stdio, the subset of MCP a tools-only server needs."""

    def __init__(self, computer: MCPComputer):
        self.computer = computer

    async def handle(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        mid = msg.get("id")
        if mid is None:          # notification (e.g. notifications/initialized)
            return None
        try:
            if method == "initialize":
                requested = (msg.get("params") or {}).get("protocolVersion")
                result: Any = {"protocolVersion": requested or PROTOCOL_VERSION,
                               "capabilities": {"tools": {"listChanged": False}},
                               "serverInfo": SERVER_INFO,
                               "instructions": (
                                   "Use see_screen, then do_actions with coordinates from "
                                   "that screenshot. Sensitive steps (send, pay, delete) "
                                   "must be done by the user. " +
                                   ("DRY RUN: nothing is performed." if self.computer.dry_run
                                    else "LIVE: actions really happen on the user's computer."))}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                tools = [t for t in TOOLS
                         if t["name"] != "run_task" or self.computer.task_runner is not None]
                result = {"tools": tools}
            elif method == "tools/call":
                p = msg.get("params") or {}
                result = await self.computer.call(str(p.get("name")), p.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid,
                        "error": {"code": -32601, "message": f"method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": mid, "result": result}
        except Exception as e:  # pragma: no cover - defensive
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}

    async def serve(self, reader: Callable[[], str] = None,
                    writer: Callable[[str], None] = None) -> None:
        reader = reader or sys.stdin.readline
        proto = PROTOCOL_OUT or sys.stdout

        def write(line: str) -> None:
            proto.write(line + "\n")
            proto.flush()
        writer = writer or write
        while True:
            line = await asyncio.to_thread(reader)
            if not line:
                return
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                writer(json.dumps({"jsonrpc": "2.0", "id": None,
                                   "error": {"code": -32700, "message": "parse error"}}))
                continue
            reply = await self.handle(msg)
            if reply is not None:
                writer(json.dumps(reply))


def log(*a: Any) -> None:
    """stdout carries the protocol; everything human goes to stderr."""
    print("[software-brain mcp]", *a, file=sys.stderr, flush=True)


def build(args: argparse.Namespace) -> MCPComputer:
    from .executor import DesktopExecutor
    executor: ActionExecutor = DesktopExecutor() if args.execute else DryRunExecutor()
    kernel = None
    if not args.no_kernel:
        from ..security.security_kernel import SecurityKernel
        kernel = SecurityKernel()
    title_fn = getattr(executor, "window_title", None)
    gate = SafetyGate(kernel, window_title=title_fn)
    source = None
    try:
        from .frames import ScreenFrameSource
        # run_task's model needs full frames; see_screen renders on demand either way
        source = ScreenFrameSource(encode_full=bool(args.model), full_max_width=SCREENSHOT_MAX_WIDTH)
    except Exception as e:  # pragma: no cover - env dependent
        log(f"screen capture unavailable: {e}")

    runner = None
    if args.model:
        runner = _task_runner(args, source, executor, gate)
    return MCPComputer(source, executor, gate, dry_run=not args.execute, task_runner=runner)


def _task_runner(args, source, executor, gate):
    """run_task: one non-persistent StreamingAgentLoop per task, with a model."""
    from .loop import StreamingAgentLoop
    from .models import make_model
    from .instant import InstantPolicy
    from .safety import deny_all
    handle = make_model(args.model)
    policy = InstantPolicy(handle.policy(image_max_width=SCREENSHOT_MAX_WIDTH,
                                         name=f"mcp:{args.model}", dry_run=not args.execute))
    lock = asyncio.Lock()

    async def run(task: str, max_actions: int) -> Dict[str, Any]:
        if source is None:
            raise ToolError("run_task needs screen capture (pip install mss pillow)")
        async with lock:        # one task at a time on one screen
            if handle.session is not None and not getattr(run, "warm", False):
                from .policy import SYSTEM_PROMPT
                await handle.session.warm_up(SYSTEM_PROMPT)
                run.warm = True
            steps: List[str] = []

            def on_event(ev) -> None:
                if ev.type.value == "action_result":
                    r = ev.data
                    params = json.dumps(r.get("params") or {})[:120]
                    steps.append(f"{r.get('kind', '?')} {params} {r.get('status', '')}".strip())
            loop = StreamingAgentLoop(source, policy, executor=executor, gate=gate,
                                      confirm=deny_all, max_actions=max_actions,
                                      on_event=on_event, persistent=False, max_seconds=600)
            summary = await loop.run(task)
            summary["steps"] = steps[-50:]
            summary["dry_run"] = not args.execute
            return summary
    return run


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Software Brain MCP server (stdio)")
    ap.add_argument("--execute", action="store_true",
                    help="really move the mouse and type (default: dry run)")
    ap.add_argument("--model", help="model for run_task, e.g. claude-code:haiku, "
                                    "anthropic:<model>, ollama:qwen2.5vl")
    ap.add_argument("--no-kernel", action="store_true", help="skip SecurityKernel (not advised)")
    args = ap.parse_args(argv)
    global PROTOCOL_OUT
    PROTOCOL_OUT = sys.stdout
    sys.stdout = sys.stderr
    computer = build(args)
    log(f"ready · {'LIVE: actions really happen' if args.execute else 'dry run'}"
        f"{' · run_task with ' + args.model if args.model else ''}")
    try:
        asyncio.run(MCPServer(computer).serve())
    except KeyboardInterrupt:
        pass
    return 0
