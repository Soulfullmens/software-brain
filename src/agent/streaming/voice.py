"""
Voice input: talk to the agent while it works.

Microphone audio is split into utterances with a simple energy-based voice
activity detector. While you are still talking, the growing utterance is
transcribed every ``partial_every`` seconds and sent to the loop as a revised
partial instruction, so the agent can start before you finish the sentence.
When you pause for ``silence_ms`` the utterance is transcribed once more and
sent as final.

Speech-to-text is pluggable (``Transcriber``). ``FasterWhisperTranscriber``
runs Whisper locally (pip install faster-whisper sounddevice). Spoken
"stop"/"pause" pause the agent at once; "continue"/"resume" resume it.

Listen modes: "always" (request-like speech only; room chatter is ignored),
"push" (hold the push-to-talk key, see pushtotalk.py) and "wake" ("hey brain,
open chrome"). For audio going straight into a realtime model, see live.py.
"""
from __future__ import annotations

import array
import asyncio
import math
import re
import time
from typing import Any, Optional

PAUSE_WORDS = {"stop", "pause", "wait", "hold on", "stop stop", "cancel"}
RESUME_WORDS = {"continue", "resume", "go on", "go ahead", "carry on"}


WAKE_WORDS = ("hey brain", "okay brain", "ok brain", "hi brain", "brain")

# Words that start a request to a computer. Used to tell "open chrome" (for the
# agent) from "yeah I'll call you later" (someone talking in the room).
COMMAND_VERBS = {
    "open", "close", "click", "double", "right", "type", "write", "press", "hit", "scroll",
    "search", "find", "look", "go", "show", "play", "pause", "watch", "start", "launch",
    "send", "reply", "save", "copy", "paste", "delete", "select", "drag", "move", "zoom",
    "undo", "redo", "switch", "minimize", "maximize", "read", "check", "apply", "make",
    "change", "add", "remove", "put", "set", "turn", "fill", "download", "upload", "book",
    "order", "help", "tell", "explain", "summarize", "research", "note", "remember", "can",
    "could", "would", "will", "please", "now", "then", "next", "again", "i",
}
CHAT_MARKERS = re.compile(
    r"\b(lol|haha|yeah|yep|nah|okay bye|see you|talk later|love you|my mom|my dad|"
    r"he said|she said|they said|on the phone|did you eat|how are you)\b", re.I)


def strip_wake(text: str, wake_words=WAKE_WORDS) -> Optional[str]:
    """The request after a wake word, "" for the wake word alone, None if absent."""
    t = text.strip()
    low = re.sub(r"[^a-z ]", " ", t.lower())
    low = re.sub(r"\s+", " ", low).strip()
    for w in sorted(wake_words, key=len, reverse=True):
        if low == w:
            return ""
        if low.startswith(w + " "):
            # cut the same number of words from the original text
            n = len(w.split())
            rest = t.split(None, n)
            return rest[n].lstrip(" ,.!?") if len(rest) > n else ""
    return None


def looks_like_command(text: str) -> Optional[bool]:
    """True: clearly a request. False: clearly chat. None: can't tell."""
    low = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    if not low:
        return False
    if CHAT_MARKERS.search(text):
        return False
    if low[0] in COMMAND_VERBS or (len(low) > 1 and low[0] in ("and", "so") and low[1] in COMMAND_VERBS):
        return True
    if any(w in ("computer", "brain", "agent") for w in low[:3]):
        return True
    return None


class Transcriber:
    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        raise NotImplementedError


class FasterWhisperTranscriber(Transcriber):
    """Local Whisper. ``language``: "en", "hi", "ur", "ar"… or None to detect it.
    ``translate``: whatever you speak comes out as English text, so the agent,
    its instant commands and its memory all work the same in any language."""

    def __init__(self, model: str = "base.en", device: str = "auto", compute_type: str = "int8",
                 language: Optional[str] = "en", translate: bool = False):
        self.language = language
        self.translate = translate
        if (language != "en" or translate) and model.endswith(".en"):
            model = model[:-3]          # English-only models can't hear other languages
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("voice needs: pip install faster-whisper sounddevice") from e
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:  # pragma: no cover
        import numpy as np
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, language=self.language, beam_size=1,
                                            task="translate" if self.translate else "transcribe",
                                            vad_filter=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()


def rms(pcm16: bytes) -> float:
    if len(pcm16) < 2:
        return 0.0
    a = array.array("h")
    a.frombytes(pcm16[: len(pcm16) // 2 * 2])
    return math.sqrt(sum(x * x for x in a) / len(a))


class VoiceListener:
    """Feeds a ``StreamingAgentLoop`` from audio blocks pushed into :meth:`push`."""

    def __init__(self, loop: Any, transcriber: Transcriber, sample_rate: int = 16000,
                 energy_threshold: float = 500.0, silence_ms: int = 700,
                 partial_every: float = 0.8, min_speech_ms: int = 250,
                 clock=time.monotonic, adaptive: bool = True,
                 noise_ratio: float = 2.5, min_threshold: float = 120.0,
                 mode: str = "always", wake_words=WAKE_WORDS, wake_window: float = 8.0,
                 addressee: Any = None, on_speech_start: Any = None, on_heard: Any = None,
                 mute_while: Any = None):
        """``mode``: "always" (every request-like utterance), "push" (only while
        the push-to-talk key is held: see :meth:`set_talking`), or "wake" (only
        utterances that start with a wake word, e.g. "hey brain, open chrome").

        ``addressee``: optional ``async (text) -> bool`` asked when an utterance
        in "always" mode can't be told apart from room chatter.
        ``on_speech_start``: called when you start talking (stops spoken replies).
        ``on_heard``: called with (text, accepted) for every final utterance."""
        if mode not in ("always", "push", "wake"):
            raise ValueError(f"unknown listen mode {mode!r}")
        self.mode = mode
        self.wake_words = wake_words
        self.wake_window = wake_window
        self.addressee = addressee
        self.on_speech_start = on_speech_start
        self.on_heard = on_heard
        self._talking = False          # push-to-talk key held
        self._armed_until = 0.0        # wake word said alone: listen for the next utterance
        self.muted = False
        # () -> bool, e.g. speaker.speaking: don't hear the agent's own voice
        self.mute_while = mute_while
        self.ignored = 0
        self.loop = loop
        self.transcriber = transcriber
        self.sample_rate = sample_rate
        self.threshold = energy_threshold
        # Adaptive mode learns the room's background noise and listens for
        # anything ``noise_ratio`` times louder: quiet rooms then hear you from
        # across the room, noisy ones don't trigger on the fan.
        self.adaptive = adaptive
        self.noise_ratio = noise_ratio
        self.min_threshold = min_threshold
        self.noise_floor: Optional[float] = None
        self.silence_s = silence_ms / 1000
        self.partial_every = partial_every
        self.min_speech_s = min_speech_ms / 1000
        self.clock = clock
        self._q: "asyncio.Queue[bytes]" = asyncio.Queue()
        self._buf = bytearray()
        self._speaking = False
        self._last_voice = 0.0
        self._last_partial = 0.0
        self._partial_task: Optional[asyncio.Task] = None
        self.utterances = 0

    def push(self, pcm16: bytes) -> None:
        """Hand in an audio block (int16 mono). Safe from the asyncio thread."""
        self._q.put_nowait(bytes(pcm16))

    def push_threadsafe(self, aio_loop: asyncio.AbstractEventLoop, pcm16: bytes) -> None:
        aio_loop.call_soon_threadsafe(self._q.put_nowait, bytes(pcm16))

    def _seconds(self, n_bytes: int) -> float:
        return n_bytes / 2 / self.sample_rate

    async def _transcribe(self, pcm: bytes) -> str:
        return (await asyncio.to_thread(self.transcriber.transcribe, pcm, self.sample_rate)).strip()

    # ── push-to-talk ──
    def set_talking(self, down: bool) -> None:
        """Push-to-talk key pressed (True) or released (False)."""
        if down and not self._talking:
            self._talking = True
            self._speaking = True
            self._buf.clear()
            self._last_partial = self._last_voice = self.clock()
            if self.on_speech_start:
                self.on_speech_start()
        elif not down and self._talking:
            self._talking = False
            self._speaking = False
            pcm = bytes(self._buf)
            self._buf.clear()
            if self._seconds(len(pcm)) >= self.min_speech_s:
                asyncio.ensure_future(self._final(pcm))

    # ── deciding what was meant for the agent ──
    def _armed(self) -> bool:
        return self.clock() < self._armed_until

    def _request_in(self, text: str) -> Optional[str]:
        """The part of ``text`` meant for the agent (partial or final), or None."""
        if self.mode == "push":
            return text
        if self.mode == "wake":
            rest = strip_wake(text, self.wake_words)
            if rest is None:
                return text if self._armed() else None
            return rest
        return text if looks_like_command(text) is not False else None

    async def _partial(self, pcm: bytes) -> None:
        text = await self._transcribe(pcm)
        if not text or not self._speaking:
            return
        req = self._request_in(text)
        # In "always" mode only clear requests start early; unclear ones wait
        # for the final transcript (and the addressee check).
        if req and (self.mode != "always" or looks_like_command(req)):
            self.loop.feed(req, final=False, replace=True)

    async def _final(self, pcm: bytes) -> None:
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
        text = await self._transcribe(pcm)
        if not text:
            return
        self.utterances += 1
        words = re.sub(r"[^a-z ]", "", text.lower()).strip()
        bare = strip_wake(text, self.wake_words)
        bare_words = re.sub(r"[^a-z ]", "", (bare if bare is not None else text).lower()).strip()
        # "stop" always works, wake word or not: it's the safe direction.
        if words in PAUSE_WORDS or bare_words in PAUSE_WORDS:
            self._heard(text, True)
            self.loop.pause("voice: " + bare_words)
            return
        if self.mode == "wake" and bare == "":
            self._armed_until = self.clock() + self.wake_window
            self._heard(text, True)
            return
        req = self._request_in(text)
        if req and self.mode == "always" and looks_like_command(req) is None and self.addressee:
            try:
                if not await self.addressee(req):
                    req = None
            except Exception:
                pass            # if the check fails, fall back to listening
        if not req:
            self.ignored += 1
            self._heard(text, False)
            return
        self._armed_until = 0.0
        self._heard(req, True)
        if re.sub(r"[^a-z ]", "", req.lower()).strip() in RESUME_WORDS:
            self.loop.resume()
        else:
            self.loop.feed(req, final=True, replace=True)

    def _heard(self, text: str, accepted: bool) -> None:
        if self.on_heard:
            try:
                self.on_heard(text, accepted)
            except Exception:
                pass

    async def process(self, block: bytes) -> None:
        now = self.clock()
        if self.mode == "push":
            if self._talking:
                self._buf.extend(block)
                if (now - self._last_partial >= self.partial_every
                        and (self._partial_task is None or self._partial_task.done())):
                    self._last_partial = now
                    self._partial_task = asyncio.ensure_future(self._partial(bytes(self._buf)))
            return
        if self.muted or (self.mute_while is not None and self.mute_while()):
            return
        level = rms(block)
        if self.adaptive:
            if not self._speaking and level < self.threshold:     # clearly not speech
                nf = self.noise_floor
                self.noise_floor = level if nf is None else 0.95 * nf + 0.05 * level
            if self.noise_floor is not None:
                self.threshold = max(self.min_threshold, self.noise_floor * self.noise_ratio)
        loud = level >= self.threshold
        if loud:
            if not self._speaking:
                self._speaking = True
                self._buf.clear()
                self._last_partial = now
                if self.on_speech_start:
                    self.on_speech_start()
            self._last_voice = now
        if not self._speaking:
            return
        self._buf.extend(block)
        if not loud and now - self._last_voice >= self.silence_s:
            self._speaking = False
            pcm = bytes(self._buf)
            self._buf.clear()
            if self._seconds(len(pcm)) - self.silence_s >= self.min_speech_s:
                await self._final(pcm)
            return
        if (now - self._last_partial >= self.partial_every
                and (self._partial_task is None or self._partial_task.done())):
            self._last_partial = now
            self._partial_task = asyncio.ensure_future(self._partial(bytes(self._buf)))

    async def run(self) -> None:
        while True:
            await self.process(await self._q.get())


async def run_microphone(listener: VoiceListener, block_ms: int = 30,
                         device: Optional[int] = None) -> None:  # pragma: no cover - needs a mic
    """Stream the default microphone into ``listener`` until cancelled."""
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as e:
        raise RuntimeError("voice needs: pip install sounddevice faster-whisper") from e
    aio = asyncio.get_running_loop()
    blocksize = int(listener.sample_rate * block_ms / 1000)

    def callback(indata, frames, t, status):
        listener.push_threadsafe(aio, bytes(indata))

    with sd.RawInputStream(samplerate=listener.sample_rate, blocksize=blocksize, channels=1,
                           dtype="int16", callback=callback, device=device):
        await listener.run()
