"""
Frame sources and change detection.

The classic computer-use loop is "screenshot -> send -> wait -> act -> repeat".
Here capture runs continuously at a fixed rate and a cheap tile diff decides
which frames are worth showing the policy at all. Unchanged frames are dropped,
so the decision stage only wakes up when the screen actually moved (or on a
periodic keyframe), and it always sees the *latest* frame rather than a stale
one queued behind others.
"""
from __future__ import annotations

import asyncio
import io
import time
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from .events import Frame

THUMB_W, THUMB_H = 128, 72  # 16:9 grayscale thumbnail used for diffing


class FrameSource:
    """Produces raw frames. Subclasses implement :meth:`capture`."""

    width: int = 0
    height: int = 0

    async def capture(self) -> Optional[Frame]:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class FrameDiffer:
    """Tile-based change detector on grayscale thumbnails.

    A frame is *emitted* when the fraction of changed tiles is at least
    ``min_change`` or when ``keyframe_every`` seconds passed since the last
    emitted frame.
    """

    def __init__(self, grid: Tuple[int, int] = (16, 9), pixel_tol: int = 10,
                 min_change: float = 0.005, keyframe_every: float = 2.0):
        self.cols, self.rows = grid
        self.pixel_tol = pixel_tol
        self.min_change = min_change
        self.keyframe_every = keyframe_every
        self._last: Optional[Frame] = None
        self._last_emit_ts = 0.0

    def reset(self) -> None:
        self._last = None
        self._last_emit_ts = 0.0

    def process(self, frame: Frame) -> Optional[Frame]:
        """Annotate ``frame`` with change info; return it if worth emitting."""
        now = frame.ts
        prev = self._last
        if prev is None or len(prev.thumb) != len(frame.thumb):
            frame.changed_ratio = 1.0
            frame.dirty = [(0, 0, frame.width, frame.height)]
            frame.keyframe = True
            self._emit(frame, now)
            return frame

        tw, th = frame.thumb_w, frame.thumb_h
        tile_w = max(1, tw // self.cols)
        tile_h = max(1, th // self.rows)
        sx = frame.width / tw
        sy = frame.height / th
        dirty: List[Tuple[int, int, int, int]] = []
        total = 0
        a, b, tol = prev.thumb, frame.thumb, self.pixel_tol
        for r in range(self.rows):
            for c in range(self.cols):
                total += 1
                x0, y0 = c * tile_w, r * tile_h
                x1 = tw if c == self.cols - 1 else x0 + tile_w
                y1 = th if r == self.rows - 1 else y0 + tile_h
                changed = False
                for y in range(y0, y1):
                    row = y * tw
                    for x in range(x0, x1):
                        if abs(a[row + x] - b[row + x]) > tol:
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    dirty.append((int(x0 * sx), int(y0 * sy),
                                  int((x1 - x0) * sx), int((y1 - y0) * sy)))

        frame.changed_ratio = len(dirty) / total if total else 0.0
        frame.dirty = dirty
        self._last = frame  # compare against the most recent capture

        if frame.changed_ratio >= self.min_change and dirty:
            self._last_emit_ts = now
            return frame
        if now - self._last_emit_ts >= self.keyframe_every:
            frame.keyframe = True
            self._last_emit_ts = now
            return frame
        return None

    def _emit(self, frame: Frame, now: float) -> None:
        self._last = frame
        self._last_emit_ts = now


class SyntheticFrameSource(FrameSource):
    """Replays a list of thumbnails. Used by tests and the offline demo.

    After the list is exhausted the last frame repeats (a static screen).
    """

    def __init__(self, thumbs: Sequence[bytes], width: int = 1280, height: int = 720,
                 thumb_w: int = THUMB_W, thumb_h: int = THUMB_H,
                 clock: Callable[[], float] = time.monotonic):
        if not thumbs:
            raise ValueError("need at least one frame")
        self._thumbs = list(thumbs)
        self.width, self.height = width, height
        self.thumb_w, self.thumb_h = thumb_w, thumb_h
        self._next = 0          # index of the frame the next capture returns
        self._seq = 0
        self._clock = clock

    def push(self, thumb: bytes) -> None:
        """Make ``thumb`` the next (and from then on, current) frame."""
        self._thumbs = self._thumbs[: self._next] + [thumb]

    async def capture(self) -> Optional[Frame]:
        idx = min(self._next, len(self._thumbs) - 1)
        thumb = self._thumbs[idx]
        self._next = idx + 1
        self._seq += 1
        return Frame(seq=self._seq, ts=self._clock(), width=self.width,
                     height=self.height, thumb=thumb,
                     thumb_w=self.thumb_w, thumb_h=self.thumb_h)


SIG_W, SIG_H = 16, 9


def signature(thumb: bytes, w: int, h: int, sw: int = SIG_W, sh: int = SIG_H) -> bytes:
    """A tiny screen fingerprint (block-averaged grayscale, sw*sh bytes)."""
    out = bytearray(sw * sh)
    for r in range(sh):
        y0, y1 = r * h // sh, max((r + 1) * h // sh, r * h // sh + 1)
        for c in range(sw):
            x0, x1 = c * w // sw, max((c + 1) * w // sw, c * w // sw + 1)
            total = n = 0
            for y in range(y0, y1):
                row = y * w
                for x in range(x0, x1):
                    total += thumb[row + x]
                    n += 1
            out[r * sw + c] = total // n if n else 0
    return bytes(out)


def signature_distance(a: bytes, b: bytes) -> float:
    """Mean absolute difference (0-255) between two equal-size signatures."""
    if not a or len(a) != len(b):
        return 255.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def solid_thumb(value: int, w: int = THUMB_W, h: int = THUMB_H) -> bytes:
    return bytes([value & 0xFF]) * (w * h)


class ScreenFrameSource(FrameSource):
    """Captures the real desktop with ``mss`` (preferred) or ``pyautogui``.

    Requires a display. Pillow is used to build the thumbnail and, when
    ``encode_full`` is set, a PNG of the full frame for vision models.
    """

    def __init__(self, monitor: int = 1, encode_full: bool = False,
                 full_max_width: int = 1280, image_format: str = "jpeg",
                 jpeg_quality: int = 70, region_fn=None):
        # Private mode: region_fn() -> (x, y, w, h) of the one window to capture,
        # or None to send a blank frame (the app isn't in front).
        self.region_fn = region_fn
        self.encode_full = encode_full
        self.full_max_width = full_max_width
        # JPEG at q70 is typically 5-10x smaller than PNG for a desktop, which
        # means less to upload and fewer image tokens: faster model replies.
        self.image_format = image_format.lower()
        self.jpeg_quality = jpeg_quality
        self._seq = 0
        self._sct = None
        self._monitor = monitor
        try:
            from PIL import Image  # noqa: F401
        except ImportError as e:  # pragma: no cover - env dependent
            raise RuntimeError("ScreenFrameSource needs Pillow: pip install pillow") from e
        try:
            import mss  # type: ignore
            self._sct = mss.mss()
            mon = self._sct.monitors[monitor]
            self.width, self.height = mon["width"], mon["height"]
        except Exception:
            self._sct = None
            try:
                import pyautogui  # type: ignore
                self.width, self.height = pyautogui.size()
            except Exception as e:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "No screen capture backend: pip install mss (and run with a display)"
                ) from e

    def _grab(self):
        from PIL import Image
        if self.region_fn is not None:
            r = self.region_fn()
            if r is None:
                return Image.new("RGB", (max(64, self.width // 2), max(36, self.height // 2)))
            x, y, w, h = (int(v) for v in r)
            if self._sct is not None:
                shot = self._sct.grab({"left": x, "top": y, "width": max(1, w), "height": max(1, h)})
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            import pyautogui  # type: ignore
            return pyautogui.screenshot(region=(x, y, w, h))
        if self._sct is not None:
            shot = self._sct.grab(self._sct.monitors[self._monitor])
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        import pyautogui  # type: ignore
        return pyautogui.screenshot()

    def _build(self) -> Frame:
        img = self._grab()
        thumb = img.convert("L").resize((THUMB_W, THUMB_H))
        image = None
        image_w = image_h = 0
        if self.encode_full:
            full = img
            if full.width > self.full_max_width:
                ratio = self.full_max_width / full.width
                full = full.resize((self.full_max_width, int(full.height * ratio)))
            buf = io.BytesIO()
            if self.image_format in ("jpeg", "jpg"):
                full.convert("RGB").save(buf, format="JPEG", quality=self.jpeg_quality)
            else:
                full.save(buf, format="PNG", optimize=False)
            image = buf.getvalue()
            image_w, image_h = full.width, full.height
        self._seq += 1
        quality = self.jpeg_quality

        def render(region=None, max_width: int = 1280):
            src = img if region is None else img.crop(
                (region[0], region[1], region[0] + region[2], region[1] + region[3]))
            if src.width > max_width:
                src = src.resize((max_width, max(1, int(src.height * max_width / src.width))))
            out = io.BytesIO()
            src.convert("RGB").save(out, format="JPEG", quality=quality)
            return out.getvalue(), src.width, src.height

        return Frame(seq=self._seq, ts=time.monotonic(), width=img.width,
                     height=img.height, thumb=thumb.tobytes(),
                     thumb_w=THUMB_W, thumb_h=THUMB_H, image=image,
                     image_w=image_w, image_h=image_h, render=render)

    async def capture(self) -> Optional[Frame]:
        # Grabbing is blocking I/O; keep the event loop free for the policy.
        return await asyncio.to_thread(self._build)

    async def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
