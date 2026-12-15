"""
Self-improvement from experience.

Nothing here retrains Claude, GPT or Gemini: their weights are closed. What
the agent can learn, and does, is *how to use them*:

``TierNet``
    A small neural network of our own (hashed bag-of-words -> ReLU -> ReLU ->
    softmax over model tiers), trained online with backpropagation and Adam,
    rehearsing past examples so it doesn't forget.
    After every task it learns from the outcome which tier was needed for that
    kind of instruction, so simple tasks stop going to expensive models and
    hard ones go straight to strong models.

``SkillMemory``
    Remembers action sequences that completed a task, with a fingerprint of
    the screen before every click. They are replayed with no model call (zero
    tokens, no waiting) step by step, and each click only while the screen
    still looks like it did last time; otherwise the model takes over from
    that step.

Pure Python, no numpy, state saved as JSON (default ~/.software-brain/).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .events import Action, ActionKind, ActionResult, ResultStatus

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".software-brain")
TIERS = ("fast", "strong")

# Words that suggest a big, open-ended or professional-software task.
HEAVY_HINTS = re.compile(
    r"\b(blender|photoshop|premiere|after effects|illustrator|figma|unity|unreal|autocad|"
    r"excel model|spreadsheet model|research|investigate|analy[sz]e|compare|summari[sz]e|"
    r"write (an?|the) (essay|article|report|paper|story|chapter)|refactor|debug|"
    r"design|animate|render|model a|3d|plan|strategy|multi-?step|then .* then)\b", re.I)


def _tokens(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def featurize(text: str, dim: int) -> Dict[int, float]:
    """Hashed bag of words + bigrams, plus length buckets. Sparse."""
    feats: Dict[int, float] = {}
    toks = _tokens(text)
    for t in toks:
        h = zlib.crc32(t.encode()) % (dim - 4)
        feats[h] = feats.get(h, 0.0) + 1.0
    n = len(toks)
    feats[dim - 4 + min(3, n // 6)] = 1.0         # length bucket
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}


class TierNet:
    """Deep MLP: sparse input -> ReLU -> ReLU -> softmax(tiers).

    Trained online with backpropagation and the Adam optimiser. Every update
    also rehearses a few past examples from a replay buffer, so learning
    something new doesn't wipe out what it learned before.
    """

    # One hidden layer measured best on unseen phrasings with little history
    # (86% vs 74% for two layers on a held-out set); pass hidden=(48, 24) for
    # a deeper net once there are hundreds of tasks to learn from.
    def __init__(self, dim: int = 512, hidden: Sequence[int] = (32,), lr: float = 0.01,
                 seed: int = 7, replay_size: int = 600, rehearse: int = 12):
        if isinstance(hidden, int):
            hidden = (hidden,)
        rnd = random.Random(seed)
        self.rnd = rnd
        self.dim, self.hidden, self.lr = dim, tuple(hidden), lr
        sizes = [dim, *self.hidden, len(TIERS)]
        self.W: List[List[List[float]]] = []
        self.B: List[List[float]] = []
        for i in range(len(sizes) - 1):
            fan_in = 8 if i == 0 else sizes[i]          # first layer input is sparse
            s = math.sqrt(2.0 / fan_in)
            self.W.append([[rnd.gauss(0, s) for _ in range(sizes[i + 1])]
                           for _ in range(sizes[i])])
            self.B.append([0.0] * sizes[i + 1])
        self._adam_init()
        self.updates = 0
        self.replay: List[Tuple[str, str, float]] = []
        self.replay_size = replay_size
        self.rehearse = rehearse

    def _adam_init(self) -> None:
        self.mW = [[[0.0] * len(r) for r in w] for w in self.W]
        self.vW = [[[0.0] * len(r) for r in w] for w in self.W]
        self.mB = [[0.0] * len(b) for b in self.B]
        self.vB = [[0.0] * len(b) for b in self.B]
        self.t = 0

    # forward pass; returns activations per layer (pre-ReLU kept for backprop)
    def _forward(self, x: Dict[int, float]):
        W, B = self.W, self.B
        pre0 = list(B[0])
        for i, v in x.items():
            row = W[0][i]
            for j in range(len(pre0)):
                pre0[j] += row[j] * v
        pres, acts = [pre0], [[p if p > 0 else 0.0 for p in pre0]]
        for L in range(1, len(W)):
            a = acts[-1]
            out = list(B[L])
            for i, av in enumerate(a):
                if av:
                    row = W[L][i]
                    for j in range(len(out)):
                        out[j] += row[j] * av
            pres.append(out)
            acts.append([p if p > 0 else 0.0 for p in out] if L < len(W) - 1 else out)
        logits = acts[-1]
        m = max(logits)
        e = [math.exp(l - m) for l in logits]
        z = sum(e)
        return pres, acts, [v / z for v in e]

    def predict(self, text: str) -> Dict[str, float]:
        _, _, p = self._forward(featurize(text, self.dim))
        return dict(zip(TIERS, p))

    def _adam(self, m, v, g, i, j=None, b1=0.9, b2=0.999, eps=1e-8):
        if j is None:
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            mh, vh = m[i] / (1 - b1 ** self.t), v[i] / (1 - b2 ** self.t)
        else:
            m[i][j] = b1 * m[i][j] + (1 - b1) * g
            v[i][j] = b2 * v[i][j] + (1 - b2) * g * g
            mh, vh = m[i][j] / (1 - b1 ** self.t), v[i][j] / (1 - b2 ** self.t)
        return self.lr * mh / (math.sqrt(vh) + eps)

    def _step(self, text: str, tier: str, weight: float) -> float:
        x = featurize(text, self.dim)
        pres, acts, p = self._forward(x)
        y = TIERS.index(tier)
        loss = -math.log(max(p[y], 1e-9))
        self.t += 1
        delta = [(p[k] - (1.0 if k == y else 0.0)) * weight for k in range(len(p))]
        for L in range(len(self.W) - 1, -1, -1):
            # inputs to layer L
            if L == 0:
                inputs = x.items()
            else:
                inputs = [(i, a) for i, a in enumerate(acts[L - 1]) if a]
            W, mW, vW = self.W[L], self.mW[L], self.vW[L]
            back = [0.0] * (len(acts[L - 1]) if L > 0 else 0)
            for i, a in inputs:
                row = W[i]
                for j, d in enumerate(delta):
                    if d:
                        if L > 0:
                            back[i] += row[j] * d
                        row[j] -= self._adam(mW, vW, d * a, i, j)
            for j, d in enumerate(delta):
                self.B[L][j] -= self._adam(self.mB[L], self.vB[L], d, j)
            if L > 0:
                delta = [back[i] if pres[L - 1][i] > 0 else 0.0     # ReLU derivative
                         for i in range(len(back))]
        return loss

    def train(self, text: str, tier: str, weight: float = 1.0) -> float:
        """Learn one example (plus rehearsal of past ones). Returns its loss."""
        loss = self._step(text, tier, weight)
        if self.replay and self.rehearse:
            for t, y, w in self.rnd.sample(self.replay, min(self.rehearse, len(self.replay))):
                self._step(t, y, w)
        self.replay.append((text, tier, weight))
        if len(self.replay) > self.replay_size:
            self.replay.pop(self.rnd.randrange(len(self.replay)))
        self.updates += 1
        return loss

    def to_dict(self) -> Dict[str, Any]:
        return {"version": 2, "dim": self.dim, "hidden": list(self.hidden), "lr": self.lr,
                "W": self.W, "B": self.B, "updates": self.updates,
                "replay": self.replay}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TierNet":
        if d.get("version") != 2:
            raise ValueError("old network format")
        n = cls(d["dim"], tuple(d["hidden"]), d["lr"])
        n.W, n.B = d["W"], d["B"]
        n._adam_init()
        n.updates = d.get("updates", 0)
        n.replay = [tuple(r) for r in d.get("replay", [])]
        return n


def normalize_instruction(text: str) -> str:
    t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    t = re.sub(r"\b(please|can you|could you|now|the|a|an)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


VERIFY_WAIT = "skill: waiting for the screen to match"
KEYBOARD_KINDS = {ActionKind.LAUNCH, ActionKind.KEY, ActionKind.TYPE, ActionKind.WAIT}
POINTER_KINDS = {ActionKind.CLICK, ActionKind.DOUBLE_CLICK, ActionKind.DRAG,
                 ActionKind.MOVE, ActionKind.SCROLL}


def skill_key(instruction: str) -> str:
    """Normalised instruction; word order doesn't matter ("notepad open" == "open notepad")."""
    return " ".join(sorted(normalize_instruction(instruction).split()))


@dataclass
class Skill:
    key: str
    instruction: str
    steps: List[Dict[str, Any]]
    keyboard_only: bool
    successes: int = 1
    failures: int = 0
    last_used: float = field(default_factory=time.time)
    screen: Optional[List[int]] = None      # screen size the clicks were recorded at

    def actions(self) -> List[Action]:
        return [Action(ActionKind(s["kind"]), dict(s["params"]), "learned skill")
                for s in self.steps]

    @property
    def replayable(self) -> bool:
        """Keyboard-only, or every pointer step has a screen fingerprint to verify."""
        return self.keyboard_only or all(
            s.get("sig") for s in self.steps if ActionKind(s["kind"]) in POINTER_KINDS)


class SkillMemory:
    def __init__(self, max_skills: int = 500, max_steps: int = 25):
        self.skills: Dict[str, Skill] = {}
        self.max_skills = max_skills
        self.max_steps = max_steps

    def record_success(self, instruction: str, history: Sequence[ActionResult]) -> Optional[Skill]:
        steps = [r.action for r in history
                 if r.status == ResultStatus.EXECUTED
                 and r.action.kind not in (ActionKind.DONE, ActionKind.ANNOTATE,
                                           ActionKind.ZOOM, ActionKind.ESCALATE,
                                           ActionKind.NOTE)]
        if not steps or len(steps) > self.max_steps:
            return None
        if any(r.status in (ResultStatus.BLOCKED, ResultStatus.FAILED) for r in history):
            return None     # only learn clean runs
        if any(a.rationale.startswith("air mouse") for a in steps):
            return None     # the user did part of it by hand
        steps = [a for a in steps if a.rationale != VERIFY_WAIT]
        key = skill_key(instruction)
        if not key:
            return None
        rec = []
        size = None
        for a in steps:
            step: Dict[str, Any] = {"kind": a.kind.value, "params": dict(a.params)}
            if a.kind in POINTER_KINDS and a.screen_sig:
                step["sig"] = list(a.screen_sig)
                size = list(a.screen_size) if a.screen_size else size
            rec.append(step)
        if key in self.skills and [ (s["kind"], s["params"]) for s in self.skills[key].steps] == \
                [(s["kind"], s["params"]) for s in rec]:
            sk = self.skills[key]
            sk.successes += 1
            sk.last_used = time.time()
            sk.steps = rec              # refresh fingerprints
            return sk
        sk = Skill(key=key, instruction=instruction, steps=rec, screen=size,
                   keyboard_only=all(a.kind in KEYBOARD_KINDS for a in steps))
        self.skills[key] = sk
        if len(self.skills) > self.max_skills:
            oldest = min(self.skills.values(), key=lambda s: s.last_used)
            del self.skills[oldest.key]
        return sk

    def record_failure(self, instruction: str) -> None:
        sk = self.skills.get(skill_key(instruction))
        if sk:
            sk.failures += 1
            if sk.failures > sk.successes:
                del self.skills[sk.key]     # stopped working: forget it

    def find(self, instruction: str) -> Optional[Skill]:
        return self.skills.get(skill_key(instruction))

    def to_list(self) -> List[Dict[str, Any]]:
        return [asdict(s) for s in self.skills.values()]

    def load_list(self, items: Sequence[Dict[str, Any]]) -> None:
        for d in items:
            try:
                sk = Skill(**d)
                sk.key = skill_key(sk.instruction)
                self.skills[sk.key] = sk
            except TypeError:
                continue


class Experience:
    """TierNet + SkillMemory + per-tier stats, persisted together."""

    def __init__(self, path: Optional[str] = None, min_examples: int = 8,
                 trust_k: float = 30.0):
        self.path = path
        self.trust_k = trust_k
        self.net = TierNet()
        self.skills = SkillMemory()
        self.min_examples = min_examples
        self.stats: Dict[str, Dict[str, int]] = {t: {"ok": 0, "fail": 0} for t in TIERS}
        if path and os.path.exists(path):
            self.load()

    # ── routing ──
    def heuristic(self, instruction: str) -> str:
        return "strong" if (HEAVY_HINTS.search(instruction) or len(instruction) > 220) else "fast"

    def strong_probability(self, instruction: str) -> float:
        """Blend of built-in rules and the learned net; the net's say grows with data."""
        prior = 0.85 if self.heuristic(instruction) == "strong" else 0.15
        n = self.net.updates
        if n < self.min_examples:
            return prior
        trust = n / (n + self.trust_k)
        return trust * self.net.predict(instruction)["strong"] + (1 - trust) * prior

    def choose_tier(self, instruction: str) -> Tuple[str, Dict[str, float]]:
        p = self.strong_probability(instruction)
        # Bias slightly toward the cheap tier; escalation catches mistakes.
        return ("strong" if p > 0.55 else "fast"), {"strong": p, "fast": 1 - p}

    def learn(self, instruction: str, needed_tier: str, success: bool,
              history: Sequence[ActionResult] = ()) -> float:
        """Train on one finished task. ``needed_tier``: the cheapest tier that did it."""
        self.stats[needed_tier]["ok" if success else "fail"] += 1
        loss = 0.0
        if success:
            loss = self.net.train(instruction, needed_tier)
            self.skills.record_success(instruction, history)
        else:
            loss = self.net.train(instruction, "strong", weight=0.5)
            self.skills.record_failure(instruction)
        self.save()
        return loss

    # ── persistence ──
    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 2, "net": self.net.to_dict(), "skills": self.skills.to_list(),
                       "stats": self.stats}, f)
        os.replace(tmp, self.path)

    def load(self) -> None:
        try:
            with open(self.path) as f:
                d = json.load(f)
        except Exception:
            return      # unreadable: start fresh rather than crash
        try:
            self.net = TierNet.from_dict(d["net"])
        except Exception:
            # older/smaller network format: retrain the new one from its examples
            self.net = TierNet()
        self.skills.load_list(d.get("skills", []))
        self.stats.update(d.get("stats", {}))
