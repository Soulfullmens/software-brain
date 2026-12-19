"""
live.py — Live mode: one realtime model hears you, watches the screen and acts
while you talk. Talk over it and it stops speaking; say "stop" and the work stops.

    python live_agent.py --live gemini-live:<model> --execute          # GEMINI_API_KEY
    python live_agent.py --live openai-realtime:<model> --execute      # OPENAI_API_KEY

Your microphone streams as audio (16 kHz PCM) and the screen as JPEG frames
(about one a second while it changes, fewer when idle). The model answers in
voice and calls tools:

  act    run actions (click, type, key, scroll, drag, launch…) through the SafetyGate;
         sensitive ones (send, pay, delete…) still wait for your yes in the terminal
  task   hand longer multi-step work to the regular planner loop
  say    show a short message on screen (the live panel) and in the terminal

Same safety as everything else: dry run unless --execute, the SafetyGate and
SecurityKernel on every action, mouse movement and Esc twice stop it.

Privacy: while Live is on, your voice and the whole screen stream to the Live
model's provider. Use the normal mode (local speech-to-text) if you'd rather not.

Echo: without headphones the model can hear itself. By default the microphone is
muted while the model speaks (half duplex); pass --duplex with headphones to talk
over it.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .events import INPUT_KINDS, Action, ActionKind
from .frames import FrameSource, signature, signature_distance
from .safety import SafetyGate

LIVE_SYSTEM = """You are Software Brain in Live mode: you hear the user and see their screen \
live, and you operate their computer for them through tools.
- Act with the `act` tool; coordinates are pixels in the LATEST screen frame you received.
- Keep spoken replies very short (a few words) while you work; say what you did when done.
- For long multi-step work (research, forms, many apps) use `task` and let the planner run it.
- If the user says stop, stop calling tools at once.
- Never type passwords or payment details; sensitive steps are confirmed by the user.
- Only use legal sources for media. Never invent facts about the user; ask instead."""

ACT_KINDS = sorted(k.value for k in INPUT_KINDS | {ActionKind.WAIT})

TOOL_DECLS = [
    {"name": "act",
     "description": "Run mouse/keyboard actions in order on the user's computer. Kinds: click "
                    "{x,y,button}, double_click {x,y}, drag {x,y,to_x,to_y}, move {x,y}, type "
                    "{text}, key {key e.g. 'ctrl+s'}, scroll {amount,direction}, launch {name}, "
                    "wait {seconds}. x/y are pixels in the latest screen frame.",
     "parameters": {"type": "object", "required": ["actions"], "properties": {
         "actions": {"type": "array", "items": {"type": "object", "required": ["kind"],
                     "properties": {"kind": {"type": "string", "enum": ACT_KINDS},
                                    "params": {"type": "object"},
                                    "rationale": {"type": "string"}}}}}}},
    {"name": "task",
     "description": "Hand a longer multi-step task, in plain words, to the planner agent.",
     "parameters": {"type": "object", "required": ["text"],
                    "properties": {"text": {"type": "string"}}}},
    {"name": "say",
     "description": "Show a short message to the user on screen.",
     "parameters": {"type": "object", "required": ["text"],
                    "properties": {"text": {"type": "string"}}}},
]


@dataclass
class LiveEvent:
    kind: str                     # audio | text | transcript | heard | tool_call | interrupted | turn_done | ready | error
    data: Dict[str, Any] = field(default_factory=dict)


# ── providers: message shapes only ───────────────────────────────────────

class LiveProvider:
    name = "live"
    in_rate = 16000               # microphone sample rate the provider wants
    out_rate = 24000              # sample rate of the audio it sends back

    def url(self) -> str: raise NotImplementedError
    def headers(self) -> Dict[str, str]: return {}
    def setup(self, system: str, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]: raise NotImplementedError
    def audio(self, pcm16: bytes) -> Dict[str, Any]: raise NotImplementedError
    def frame(self, jpeg: bytes) -> Dict[str, Any]: raise NotImplementedError
    def tool_result(self, call_id: str, name: str, result: str) -> List[Dict[str, Any]]: raise NotImplementedError
    def parse(self, msg: Dict[str, Any]) -> List[LiveEvent]: raise NotImplementedError


class GeminiLive(LiveProvider):
    """Gemini Live API (BidiGenerateContent over WebSocket)."""
    name = "gemini-live"
    URL = ("wss://generativelanguage.googleapis.com/ws/"
           "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model if model.startswith("models/") else f"models/{model}"
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("gemini-live needs GEMINI_API_KEY (or GOOGLE_API_KEY)")

    def url(self) -> str:
        return f"{self.URL}?key={self.api_key}"

    def setup(self, system, tools):
        return [{"setup": {
            "model": self.model,
            "generationConfig": {"responseModalities": ["AUDIO"]},
            "systemInstruction": {"parts": [{"text": system}]},
            "tools": [{"functionDeclarations": tools}],
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }}]

    def audio(self, pcm16):
        return {"realtimeInput": {"audio": {"data": base64.b64encode(pcm16).decode(),
                                            "mimeType": f"audio/pcm;rate={self.in_rate}"}}}

    def frame(self, jpeg):
        return {"realtimeInput": {"video": {"data": base64.b64encode(jpeg).decode(),
                                            "mimeType": "image/jpeg"}}}

    def tool_result(self, call_id, name, result):
        return [{"toolResponse": {"functionResponses": [
            {"id": call_id, "name": name, "response": {"result": result}}]}}]

    def parse(self, msg):
        out: List[LiveEvent] = []
        if "setupComplete" in msg:
            out.append(LiveEvent("ready"))
        sc = msg.get("serverContent") or {}
        if sc.get("interrupted"):
            out.append(LiveEvent("interrupted"))
        for part in (sc.get("modelTurn") or {}).get("parts", []):
            inline = part.get("inlineData") or {}
            if inline.get("mimeType", "").startswith("audio/") and inline.get("data"):
                out.append(LiveEvent("audio", {"pcm": base64.b64decode(inline["data"])}))
            if part.get("text"):
                out.append(LiveEvent("text", {"text": part["text"]}))
        if (sc.get("outputTranscription") or {}).get("text"):
            out.append(LiveEvent("transcript", {"text": sc["outputTranscription"]["text"]}))
        if (sc.get("inputTranscription") or {}).get("text"):
            out.append(LiveEvent("heard", {"text": sc["inputTranscription"]["text"]}))
        if sc.get("turnComplete"):
            out.append(LiveEvent("turn_done"))
        for fc in (msg.get("toolCall") or {}).get("functionCalls", []):
            out.append(LiveEvent("tool_call", {"id": fc.get("id", ""), "name": fc.get("name", ""),
                                               "args": fc.get("args") or {}}))
        if "error" in msg:
            out.append(LiveEvent("error", {"text": json.dumps(msg["error"])[:300]}))
        return out


class OpenAIRealtime(LiveProvider):
    """OpenAI Realtime API over WebSocket (experimental: not yet run against the live API)."""
    name = "openai-realtime"
    in_rate = 24000

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("openai-realtime needs OPENAI_API_KEY")
        self._args: Dict[str, str] = {}

    def url(self) -> str:
        return f"wss://api.openai.com/v1/realtime?model={self.model}"

    def headers(self):
        return {"Authorization": f"Bearer {self.api_key}"}

    def setup(self, system, tools):
        return [{"type": "session.update", "session": {
            "instructions": system,
            "tools": [{"type": "function", **t} for t in tools],
            "input_audio_format": "pcm16", "output_audio_format": "pcm16",
            "turn_detection": {"type": "server_vad"},
            "input_audio_transcription": {"model": "whisper-1"},
        }}]

    def audio(self, pcm16):
        return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm16).decode()}

    def frame(self, jpeg):
        return {"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [
                {"type": "input_image",
                 "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}]}}

    def tool_result(self, call_id, name, result):
        return [{"type": "conversation.item.create",
                 "item": {"type": "function_call_output", "call_id": call_id, "output": result}},
                {"type": "response.create"}]

    def parse(self, msg):
        t = msg.get("type", "")
        if t in ("session.created", "session.updated"):
            return [LiveEvent("ready")]
        if t in ("response.audio.delta", "response.output_audio.delta") and msg.get("delta"):
            return [LiveEvent("audio", {"pcm": base64.b64decode(msg["delta"])})]
        if t in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
            return [LiveEvent("transcript", {"text": msg.get("delta", "")})]
        if t == "conversation.item.input_audio_transcription.completed":
            return [LiveEvent("heard", {"text": msg.get("transcript", "")})]
        if t == "input_audio_buffer.speech_started":
            return [LiveEvent("interrupted")]
        if t == "response.function_call_arguments.done":
            try:
                args = json.loads(msg.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            return [LiveEvent("tool_call", {"id": msg.get("call_id", ""), "name": msg.get("name", ""),
                                            "args": args})]
        if t == "response.done":
            return [LiveEvent("turn_done")]
        if t == "error":
            return [LiveEvent("error", {"text": json.dumps(msg.get("error"))[:300]})]
        return []


class GeminiInteractions(LiveProvider):
    """Gemini Live Interactions API over WebSocket. Needed for gemini-live-duplex-1
    (full duplex: it listens while it talks); also works with gemini-live-1."""
    name = "gemini-live-interactions"
    URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
    full_duplex = False    # set per model in __init__

    def __init__(self, model: str, api_key: Optional[str] = None, thinking: str = "low"):
        self.model = model.removeprefix("models/")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("gemini-live needs GEMINI_API_KEY (or GOOGLE_API_KEY)")
        self.full_duplex = "duplex" in self.model
        self.thinking = thinking
        self._transcripts: Dict[str, List[str]] = {}
        self._sources: Dict[str, str] = {}

    def url(self) -> str:
        return self.URL

    def headers(self):
        return {"x-goog-api-key": self.api_key}

    def setup(self, system, tools):
        return [{"event_type": "interaction.create", "model": self.model, "store": False,
                 "system_instruction": system,
                 "tools": [{"type": "function", **t} for t in tools],
                 "generation_config": {
                     "thinking_level": self.thinking,
                     "audio_config": {"input_stream": f"audio/pcm;rate={self.in_rate}"}}}]

    def audio(self, pcm16):
        return {"event_type": "input.audio.append", "data": base64.b64encode(pcm16).decode()}

    def frame(self, jpeg):
        return {"event_type": "input.video.append", "mime_type": "image/jpeg",
                "data": base64.b64encode(jpeg).decode()}

    def tool_result(self, call_id, name, result):
        return [{"event_type": "function_result", "call_id": call_id, "name": name,
                 "is_error": result.startswith("error"), "result": {"result": result}}]

    def parse(self, msg):
        t = msg.get("event_type", "")
        if t in ("interaction.created", "interaction.connected"):
            return [LiveEvent("ready")]
        if t == "output.audio.append" and msg.get("data"):
            return [LiveEvent("audio", {"pcm": base64.b64decode(msg["data"])})]
        if t == "output.interrupted":
            return [LiveEvent("interrupted")]
        if t == "output.transcript.start":
            tid = msg.get("transcript_id", "")
            self._transcripts[tid], self._sources[tid] = [], msg.get("source") or "model"
            return []
        if t == "output.transcript.delta":
            if msg.get("transcription_type") != "interim" and msg.get("text"):
                self._transcripts.setdefault(msg.get("transcript_id", ""), []).append(msg["text"])
            return []
        if t == "output.transcript.stop":
            tid = msg.get("transcript_id", "")
            text = "".join(self._transcripts.pop(tid, [])).strip()
            src = self._sources.pop(tid, "model")
            if not text:
                return []
            if src == "user":
                return [LiveEvent("heard", {"text": text})]
            return [LiveEvent("transcript", {"text": text}), LiveEvent("turn_done")]
        if t == "function_call":
            args = msg.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            return [LiveEvent("tool_call", {"id": msg.get("call_id", ""), "name": msg.get("name", ""),
                                            "args": args})]
        if t == "interaction.requires_reconnection":
            return [LiveEvent("error", {"text": "the server asked to reconnect; restart Live mode"})]
        if t in ("interaction.completed", "interaction.cancelled"):
            return [LiveEvent("error", {"text": f"session ended ({t})"})]
        if t == "error":
            return [LiveEvent("error", {"text": json.dumps(msg.get("error", msg))[:300]})]
        return []


def make_provider(spec: str) -> LiveProvider:
    vendor, _, model = spec.partition(":")
    if vendor == "gemini-live":
        model = model or "gemini-live-1"
        # the duplex model only speaks the Live Interactions protocol
        return GeminiInteractions(model) if "duplex" in model else GeminiLive(model)
    if vendor == "gemini-interactions":
        return GeminiInteractions(model or "gemini-live-1")
    if vendor == "openai-realtime":
        return OpenAIRealtime(model or "gpt-realtime")
    raise ValueError(f"unknown live provider {vendor!r}: use gemini-live:<model> or "
                     f"openai-realtime:<model>")


# ── transport ────────────────────────────────────────────────────────────

class Transport:
    async def send(self, msg: Dict[str, Any]) -> None: raise NotImplementedError
    async def recv(self) -> Optional[Dict[str, Any]]: raise NotImplementedError
    async def close(self) -> None: pass


class WebSocketTransport(Transport):  # pragma: no cover - needs the network
    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None):
        self.url, self.hdrs, self.ws = url, headers or {}, None

    async def connect(self) -> "WebSocketTransport":
        try:
            import websockets  # type: ignore
        except ImportError as e:
            raise RuntimeError("Live mode needs: pip install websockets") from e
        try:
            self.ws = await websockets.connect(self.url, additional_headers=self.hdrs,
                                               max_size=None)
        except TypeError:       # older websockets
            self.ws = await websockets.connect(self.url, extra_headers=self.hdrs, max_size=None)
        return self

    async def send(self, msg):
        await self.ws.send(json.dumps(msg))

    async def recv(self):
        try:
            raw = await self.ws.recv()
        except Exception:
            return None
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "replace")
        return json.loads(raw)

    async def close(self):
        if self.ws is not None:
            await self.ws.close()


# ── the session ──────────────────────────────────────────────────────────

class LiveSession:
    """Runs one Live conversation: mic + screen up, voice + tool calls down."""

    def __init__(self, provider: LiveProvider, transport: Transport,
                 source: Optional[FrameSource], executor: Any, gate: SafetyGate,
                 confirm: Callable[[Action, str], Awaitable[bool]],
                 dry_run: bool = True,
                 task: Optional[Callable[[str], None]] = None,
                 play: Optional[Callable[[bytes], None]] = None,
                 stop_audio: Optional[Callable[[], None]] = None,
                 log: Callable[[str], None] = print,
                 paused: Callable[[], bool] = lambda: False,
                 frame_every: float = 1.0, idle_every: float = 5.0,
                 frame_width: int = 1024, duplex: bool = False):
        self.p, self.t = provider, transport
        self.source, self.executor, self.gate, self.confirm = source, executor, gate, confirm
        self.dry_run, self.task, self.play, self.stop_audio = dry_run, task, play, stop_audio
        self.log, self.paused = log, paused
        self.frame_every, self.idle_every, self.frame_width = frame_every, idle_every, frame_width
        self.duplex = duplex
        self.scale = (1.0, 1.0)
        self.model_speaking_until = 0.0
        self.ready = asyncio.Event()
        self.closed = False
        self.stats = {"frames_sent": 0, "audio_chunks_sent": 0, "tool_calls": 0, "actions": 0}
        self._last_sig: Optional[bytes] = None
        self._last_frame_ts = 0.0
        self._transcript: List[str] = []

    # upstream
    async def start(self) -> None:
        for m in self.p.setup(LIVE_SYSTEM, TOOL_DECLS):
            await self.t.send(m)

    def mic_open(self) -> bool:
        """Half duplex: don't send the model its own voice coming out of the speakers."""
        return self.duplex or time.monotonic() >= self.model_speaking_until

    async def send_audio(self, pcm16: bytes) -> None:
        if self.closed:
            return
        if not self.mic_open():
            if not getattr(self.p, "full_duplex", False):
                return
            pcm16 = bytes(len(pcm16))   # duplex models need a continuous stream: send silence
        if self.p.in_rate != 16000:
            pcm16 = resample16(pcm16, 16000, self.p.in_rate)
        await self.t.send(self.p.audio(pcm16))
        self.stats["audio_chunks_sent"] += 1

    async def send_frame_if_changed(self, force: bool = False) -> bool:
        if self.source is None or self.closed:
            return False
        frame = await self.source.capture()
        if frame is None or frame.render is None:
            return False
        now = time.monotonic()
        sig = signature(frame.thumb, frame.thumb_w, frame.thumb_h)
        changed = self._last_sig is None or signature_distance(sig, self._last_sig) > 0.02
        if not (force or changed or now - self._last_frame_ts >= self.idle_every):
            return False
        jpeg, w, h = await asyncio.to_thread(frame.render, None, self.frame_width)
        self.scale = (frame.width / max(1, w), frame.height / max(1, h))
        await self.t.send(self.p.frame(jpeg))
        self._last_sig, self._last_frame_ts = sig, now
        self.stats["frames_sent"] += 1
        return True

    async def screen_loop(self) -> None:
        while not self.closed:
            await self.send_frame_if_changed()
            await asyncio.sleep(self.frame_every)

    # downstream
    async def recv_loop(self) -> None:
        while not self.closed:
            msg = await self.t.recv()
            if msg is None:
                self.log("live: connection closed")
                self.closed = True
                return
            for ev in self.p.parse(msg):
                await self.handle(ev)

    async def handle(self, ev: LiveEvent) -> None:
        if ev.kind == "ready":
            self.ready.set()
        elif ev.kind == "audio":
            pcm = ev.data["pcm"]
            secs = len(pcm) / 2 / self.p.out_rate
            self.model_speaking_until = max(time.monotonic(), self.model_speaking_until) + secs
            if self.play:
                self.play(pcm)
        elif ev.kind == "interrupted":
            self.model_speaking_until = 0.0
            if self.stop_audio:
                self.stop_audio()
        elif ev.kind == "transcript":
            self._transcript.append(ev.data.get("text", ""))
        elif ev.kind == "turn_done":
            said = "".join(self._transcript).strip()
            self._transcript.clear()
            if said:
                self.log(f"  🔊 {said}")
        elif ev.kind == "heard":
            self.log(f"  🎙 {ev.data.get('text', '').strip()}")
        elif ev.kind == "text":
            self.log(f"  💬 {ev.data.get('text', '').strip()}")
        elif ev.kind == "tool_call":
            self.stats["tool_calls"] += 1
            result = await self.run_tool(ev.data.get("name", ""), ev.data.get("args") or {})
            for m in self.p.tool_result(ev.data.get("id", ""), ev.data.get("name", ""), result):
                await self.t.send(m)
        elif ev.kind == "error":
            self.log(f"  ✗ live error: {ev.data.get('text')}")

    async def run_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name == "say":
            self.log(f"  💬 {str(args.get('text', ''))[:300]}")
            return "shown"
        if name == "task":
            text = str(args.get("text", "")).strip()
            if not text:
                return "error: empty task"
            if self.task is None:
                return "error: no planner available; use act"
            self.task(text)
            self.log(f"  ↪ handed to the planner: {text}")
            return "the planner is working on it"
        if name != "act":
            return f"error: unknown tool {name}"
        if self.paused():
            return "paused by the user: do nothing until they say continue"
        lines = []
        for i, raw in enumerate(list(args.get("actions") or [])[:20], 1):
            try:
                action = self._action(raw)
            except ValueError as e:
                lines.append(f"{i}. error: {e}")
                break
            label = f"{i}. {action.kind.value} {json.dumps(action.model_params or {})}"
            if action.kind == ActionKind.WAIT:
                await asyncio.sleep(min(float(action.params.get("seconds", 1) or 0), 5.0))
                lines.append(f"{label}: waited")
                continue
            decision = await self.gate.check(action)
            if not decision.allowed:
                lines.append(f"{label}: blocked ({decision.reason}); stopped")
                break
            if decision.needs_confirmation:
                self.log(f"  ⚠ live wants to: {label} ({decision.reason})")
                if not await self.confirm(action, decision.reason):
                    lines.append(f"{label}: the user said no; stopped")
                    break
            try:
                await self.executor.execute(action)
            except Exception as e:  # pragma: no cover - desktop dependent
                lines.append(f"{label}: failed ({e}); stopped")
                break
            self.stats["actions"] += 1
            self.log(f"  {'[dry run]' if self.dry_run else '[done]'} {label}")
            lines.append(f"{label}: {'planned (dry run: the screen will not change)' if self.dry_run else 'done'}")
        return "\n".join(lines) or "nothing to do"

    def _action(self, raw: Dict[str, Any]) -> Action:
        if not isinstance(raw, dict) or str(raw.get("kind", "")).lower() not in ACT_KINDS:
            raise ValueError(f"bad action {raw!r}")
        params = dict(raw.get("params") or {})
        model_params = dict(params)
        sx, sy = self.scale
        for kx, ky in (("x", "y"), ("to_x", "to_y")):
            if kx in params and ky in params:
                params[kx] = int(round(float(params[kx]) * sx))
                params[ky] = int(round(float(params[ky]) * sy))
        return Action(ActionKind(str(raw["kind"]).lower()), params,
                      str(raw.get("rationale", ""))[:200], model_params=model_params)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()


def resample16(pcm16: bytes, src: int, dst: int) -> bytes:
    """Linear resampling of int16 mono PCM (good enough for speech)."""
    import array
    a = array.array("h")
    a.frombytes(pcm16[: len(pcm16) // 2 * 2])
    if not a or src == dst:
        return pcm16
    n = int(len(a) * dst / src)
    out = array.array("h", [0] * n)
    for i in range(n):
        pos = i * src / dst
        j = int(pos)
        frac = pos - j
        nxt = a[j + 1] if j + 1 < len(a) else a[j]
        out[i] = int(a[j] + (nxt - a[j]) * frac)
    return out.tobytes()


class AudioPlayer:  # pragma: no cover - needs a sound card
    """Plays the model's voice; ``clear()`` cuts it off when you talk over it."""

    def __init__(self, rate: int = 24000, max_seconds: float = 0.0):
        import sounddevice as sd  # type: ignore
        self._buf = bytearray()
        self.max_bytes = int(rate * 2 * max_seconds)
        self._stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16",
                                          callback=self._cb, blocksize=int(rate * 0.02))
        self._stream.start()

    def _cb(self, outdata, frames, t, status):
        need = frames * 2
        chunk = bytes(self._buf[:need])
        del self._buf[:need]
        outdata[:] = chunk + b"\x00" * (need - len(chunk))

    def play(self, pcm: bytes) -> None:
        self._buf.extend(pcm)
        if self.max_bytes and len(self._buf) > self.max_bytes:     # keep playback shallow
            del self._buf[: len(self._buf) - self.max_bytes]

    def clear(self) -> None:
        self._buf.clear()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


async def run_live(session: LiveSession, mic_rate: int = 16000,
                   block_ms: int = 40) -> None:  # pragma: no cover - needs mic + network
    """Connects the microphone and screen to a started LiveSession until cancelled."""
    import sounddevice as sd  # type: ignore
    aio = asyncio.get_running_loop()
    q: "asyncio.Queue[bytes]" = asyncio.Queue()

    def cb(indata, frames, t, status):
        aio.call_soon_threadsafe(q.put_nowait, bytes(indata))

    await session.start()
    tasks = [asyncio.create_task(session.recv_loop())]
    await asyncio.wait_for(session.ready.wait(), timeout=20)
    await session.send_frame_if_changed(force=True)
    tasks.append(asyncio.create_task(session.screen_loop()))
    with sd.RawInputStream(samplerate=mic_rate, channels=1, dtype="int16",
                           blocksize=int(mic_rate * block_ms / 1000), callback=cb):
        try:
            while not session.closed:
                await session.send_audio(await q.get())
        finally:
            for t in tasks:
                t.cancel()
            await session.close()
