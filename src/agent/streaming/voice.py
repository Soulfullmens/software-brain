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

Note: this is streaming speech-to-text feeding text to the model, not audio
tokens going straight into the model as in Skydive. No public Claude or GPT
vision API takes live audio + video in one stream today.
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


class Transcriber:
    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        raise NotImplementedError


class FasterWhisperTranscriber(Transcriber):
    def __init__(self, model: str = "base.en", device: str = "auto", compute_type: str = "int8"):
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("voice needs: pip install faster-whisper sounddevice") from e
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, pcm16: bytes, sample_rate: int) -> str:  # pragma: no cover
        import numpy as np
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1,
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
                 noise_ratio: float = 2.5, min_threshold: float = 120.0):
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

    async def _partial(self, pcm: bytes) -> None:
        text = await self._transcribe(pcm)
        if text and self._speaking:
            self.loop.feed(text, final=False, replace=True)

    async def _final(self, pcm: bytes) -> None:
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
        text = await self._transcribe(pcm)
        if not text:
            return
        self.utterances += 1
        words = re.sub(r"[^a-z ]", "", text.lower()).strip()
        if words in PAUSE_WORDS:
            self.loop.pause("voice: " + words)
        elif words in RESUME_WORDS:
            self.loop.resume()
        else:
            self.loop.feed(text, final=True, replace=True)

    async def process(self, block: bytes) -> None:
        now = self.clock()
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
