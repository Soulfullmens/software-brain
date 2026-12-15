"""
Hand gestures from a webcam: point at things, stop the agent with your palm.

A hand tracker (MediaPipe's HandLandmarker by default; the model downloads
once, ~8 MB) gives 21 landmarks per frame.
This module turns them into:

  point      index finger out, others curled -> the spot you point at on the
             screen is sent to the model ("click that", "make this red")
  open palm  all fingers out, held briefly   -> pause the agent at once
  pinch      thumb + index together          -> click where you point
                                                ("air mouse", off by default;
                                                still goes through the safety gate)

Where you point is mapped to the screen by a calibration: point at the four
screen corners once and a homography maps fingertip-in-camera to screen
pixels. Without calibration a sensible default box is used.

Gestures never answer confirmation prompts: approving a payment by accident
with a wave would be too easy. Confirmations stay on the keyboard (y/N).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .events import Action, ActionKind

Point = Tuple[float, float]
WRIST, THUMB_IP, THUMB_TIP = 0, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP, PINKY_MCP, PINKY_PIP, PINKY_TIP = 14, 16, 17, 18, 20

POINT, OPEN_PALM, PINCH, FIST, OTHER, NONE = "point", "open_palm", "pinch", "fist", "other", "none"


def _d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_states(lm: Sequence[Point]) -> Dict[str, bool]:
    """Which fingers are extended. Distance-based, so hand rotation doesn't matter."""
    w = lm[WRIST]

    def ext(tip: int, pip: int) -> bool:
        return _d(w, lm[tip]) > _d(w, lm[pip]) * 1.15

    return {
        "thumb": _d(lm[THUMB_TIP], lm[PINKY_MCP]) > _d(lm[THUMB_IP], lm[PINKY_MCP]) * 1.1,
        "index": ext(INDEX_TIP, INDEX_PIP),
        "middle": ext(MIDDLE_TIP, MIDDLE_PIP),
        "ring": ext(RING_TIP, RING_PIP),
        "pinky": ext(PINKY_TIP, PINKY_PIP),
    }


def classify(lm: Optional[Sequence[Point]]) -> str:
    if not lm or len(lm) < 21:
        return NONE
    size = _d(lm[WRIST], lm[MIDDLE_MCP]) or 1e-6
    f = finger_states(lm)
    palm = ((lm[WRIST][0] + lm[INDEX_MCP][0] + lm[PINKY_MCP][0]) / 3,
            (lm[WRIST][1] + lm[INDEX_MCP][1] + lm[PINKY_MCP][1]) / 3)
    # Pinch: thumb and index tips touch with the index held out from the palm.
    # (In a fist the thumb also rests on the curled index; that is not a pinch.)
    if (_d(lm[THUMB_TIP], lm[INDEX_TIP]) < 0.3 * size
            and _d(lm[INDEX_TIP], palm) > 0.6 * size
            and not f["ring"] and not f["pinky"]):
        return PINCH
    if f["index"] and f["middle"] and f["ring"] and f["pinky"]:
        return OPEN_PALM
    if f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
        return POINT
    if not any((f["index"], f["middle"], f["ring"], f["pinky"])):
        return FIST
    return OTHER


# ─────────────────────────────────────────────────────────────────────────────
# camera -> screen mapping
# ─────────────────────────────────────────────────────────────────────────────

def _solve(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("calibration points are degenerate (all in a line?)")
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                k = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= k * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def homography(src: Sequence[Point], dst: Sequence[Point]) -> List[float]:
    """3x3 homography (row-major, h33=1) mapping 4 src points onto 4 dst points."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return _solve(a, b) + [1.0]


def apply_h(h: Sequence[float], p: Point) -> Point:
    x, y = p
    w = h[6] * x + h[7] * y + h[8]
    return ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w)


class OneEuro:
    """One Euro filter: steady when the hand is still, responsive when it moves."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[float] = None
        self.dx = 0.0
        self.t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.t = x, t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class PointerMapper:
    """Fingertip (normalised camera coords, 0-1) -> screen pixels."""

    def __init__(self, screen_w: int, screen_h: int, mirror: bool = True,
                 h: Optional[Sequence[float]] = None, box=(0.2, 0.15, 0.8, 0.75)):
        self.sw, self.sh = screen_w, screen_h
        self.mirror = mirror
        self.h = list(h) if h else None
        self.box = box          # default active region of the camera image
        self._fx, self._fy = OneEuro(), OneEuro()

    def _cam(self, p: Point) -> Point:
        return (1.0 - p[0], p[1]) if self.mirror else p

    def calibrate(self, corners_cam: Sequence[Point]) -> None:
        """corners: fingertip positions while pointing at TL, TR, BR, BL."""
        src = [self._cam(p) for p in corners_cam]
        dst = [(0, 0), (self.sw, 0), (self.sw, self.sh), (0, self.sh)]
        self.h = homography(src, dst)

    def map(self, tip: Point, t: Optional[float] = None) -> Tuple[int, int]:
        x, y = self._cam(tip)
        if self.h:
            X, Y = apply_h(self.h, (x, y))
        else:
            x0, y0, x1, y1 = self.box
            X = (x - x0) / (x1 - x0) * self.sw
            Y = (y - y0) / (y1 - y0) * self.sh
        t = time.monotonic() if t is None else t
        X, Y = self._fx(X, t), self._fy(Y, t)
        return (int(min(max(X, 0), self.sw - 1)), int(min(max(Y, 0), self.sh - 1)))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"h": self.h, "mirror": self.mirror, "screen": [self.sw, self.sh]}, f)

    @classmethod
    def load(cls, path: str, screen_w: int, screen_h: int) -> "PointerMapper":
        try:
            with open(path) as f:
                d = json.load(f)
            if d.get("screen") == [screen_w, screen_h]:
                return cls(screen_w, screen_h, d.get("mirror", True), d.get("h"))
        except Exception:
            pass
        return cls(screen_w, screen_h)


class Calibrator:
    """Point at each corner and hold still for ``hold`` seconds."""

    CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")

    def __init__(self, hold: float = 1.0, steady_px: float = 0.02):
        self.hold, self.steady = hold, steady_px
        self.samples: List[Point] = []
        self.points: List[Point] = []
        self._since: Optional[float] = None

    @property
    def done(self) -> bool:
        return len(self.points) == 4

    @property
    def current(self) -> Optional[str]:
        return None if self.done else self.CORNERS[len(self.points)]

    def feed(self, gesture: str, tip: Optional[Point], t: float) -> Optional[str]:
        """Returns the corner name when one is captured."""
        if self.done:
            return None
        if gesture != POINT or tip is None:
            self.samples, self._since = [], None
            return None
        if self.samples and _d(tip, self.samples[0]) > self.steady:
            self.samples, self._since = [], None
        if self._since is None:
            self._since = t
        self.samples.append(tip)
        if t - self._since >= self.hold:
            xs = sorted(p[0] for p in self.samples)
            ys = sorted(p[1] for p in self.samples)
            self.points.append((xs[len(xs) // 2], ys[len(ys) // 2]))
            self.samples, self._since = [], None
            return self.CORNERS[len(self.points) - 1]
        return None


# ─────────────────────────────────────────────────────────────────────────────
# controller
# ─────────────────────────────────────────────────────────────────────────────

class GestureController:
    """Turns per-frame landmarks into pointer updates, pauses and air clicks."""

    def __init__(self, loop: Any, mapper: PointerMapper, air_mouse: bool = False,
                 palm_hold: float = 0.35, point_hold: float = 0.15,
                 on_gesture: Optional[Callable[[str, Dict[str, Any]], None]] = None):
        self.loop = loop
        self.mapper = mapper
        self.air_mouse = air_mouse
        self.palm_hold = palm_hold
        self.point_hold = point_hold
        self.on_gesture = on_gesture
        self._g, self._since = NONE, 0.0
        self._fired: set = set()
        self.pointer: Optional[Tuple[int, int]] = None

    def _emit(self, name: str, **data: Any) -> None:
        if self.on_gesture:
            self.on_gesture(name, data)

    def process(self, lm: Optional[Sequence[Point]], t: Optional[float] = None) -> str:
        t = time.monotonic() if t is None else t
        g = classify(lm)
        if g != self._g:
            self._g, self._since, self._fired = g, t, set()
        held = t - self._since

        if g in (POINT, PINCH) and lm:
            # keep tracking while pinching so the click lands where you point
            if g == POINT and held >= self.point_hold or g == PINCH:
                self.pointer = self.mapper.map(lm[INDEX_TIP], t) if g == POINT else self.pointer
                if self.pointer is not None and g == POINT:
                    self.loop.set_pointer(*self.pointer, source="hand pointing")
        if g == OPEN_PALM and held >= self.palm_hold and "pause" not in self._fired:
            self._fired.add("pause")
            self.loop.pause("open palm")
            self._emit("pause")
        if (g == PINCH and self.air_mouse and self.pointer is not None
                and "click" not in self._fired):
            self._fired.add("click")
            x, y = self.pointer
            self.loop.inject(Action(ActionKind.CLICK, {"x": x, "y": y},
                                    "air mouse: user pinched"))
            self._emit("click", x=x, y=y)
        return g


HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")


def ensure_hand_model(path: Optional[str] = None) -> str:
    """Download MediaPipe's hand landmark model once (about 8 MB)."""
    path = path or os.path.join(os.path.expanduser("~"), ".software-brain",
                                "hand_landmarker.task")
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


class MediaPipeHands:
    """One-hand landmark tracker. Uses MediaPipe's Tasks API (current releases),
    or the older ``mp.solutions.hands`` on versions that still have it."""

    def __init__(self, model_path: Optional[str] = None, min_confidence: float = 0.5):
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as e:
            raise RuntimeError("camera needs: pip install mediapipe opencv-python") from e
        self.mp = mp
        self._legacy = None
        self._tasks = None
        vision = getattr(getattr(mp, "tasks", None), "vision", None)
        if vision is not None and hasattr(vision, "HandLandmarker"):
            opts = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=ensure_hand_model(model_path)),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence)
            self._tasks = vision.HandLandmarker.create_from_options(opts)
        elif hasattr(mp, "solutions"):
            self._legacy = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                                    min_detection_confidence=min_confidence)
        else:
            raise RuntimeError("this mediapipe version has no hand tracker")
        self._last_ts = -1

    def detect(self, rgb: Any, ts_ms: int) -> List[Point]:
        """Landmarks (x, y normalised to 0-1) of one hand, or [] if none."""
        if self._tasks is not None:
            ts_ms = max(int(ts_ms), self._last_ts + 1)      # must strictly increase
            self._last_ts = ts_ms
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self._tasks.detect_for_video(img, ts_ms)
            if not res.hand_landmarks:
                return []
            return [(p.x, p.y) for p in res.hand_landmarks[0]]
        res = self._legacy.process(rgb)
        if not res.multi_hand_landmarks:
            return []
        return [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]

    def close(self) -> None:
        (self._tasks or self._legacy).close()


async def run_camera(controller: GestureController, camera: int = 0, fps: float = 20.0,
                     calibrator: Optional[Calibrator] = None,
                     on_calibrated: Optional[Callable[[], None]] = None,
                     tracker: Optional[MediaPipeHands] = None
                     ) -> None:  # pragma: no cover - needs a webcam
    """Track one hand from the webcam until cancelled."""
    try:
        import cv2  # type: ignore
    except ImportError as e:
        raise RuntimeError("camera needs: pip install mediapipe opencv-python") from e
    tracker = tracker or await asyncio.to_thread(MediaPipeHands)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {camera}")
    period = 1.0 / fps
    t_start = time.monotonic()

    def grab():
        ok, frame = cap.read()
        if not ok:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return tracker.detect(rgb, int((time.monotonic() - t_start) * 1000))

    try:
        while True:
            t0 = time.monotonic()
            lm = await asyncio.to_thread(grab)
            if lm is None:
                await asyncio.sleep(0.5)
                continue
            t = time.monotonic()
            if calibrator is not None and not calibrator.done:
                corner = calibrator.feed(classify(lm), lm[INDEX_TIP] if lm else None, t)
                if corner:
                    print(f"  ✓ {corner} captured" +
                          (f" — now point at {calibrator.current}" if calibrator.current else ""))
                if calibrator.done:
                    controller.mapper.calibrate(calibrator.points)
                    if on_calibrated:
                        on_calibrated()
                continue
            controller.process(lm or None, t)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        cap.release()
        tracker.close()
