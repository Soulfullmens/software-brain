"""
Self-improvement from experience.

Nothing here retrains Claude, GPT or Gemini: their weights are closed. What
the agent can learn, and does, is *how to use them*:

``TierNet``
    A tiny neural network of our own (hashed bag-of-words -> ReLU hidden
    layer -> softmax over model tiers), trained online with backpropagation.
    After every task it learns from the outcome which tier was needed for that
    kind of instruction, so simple tasks stop going to expensive models and
    hard ones go straight to strong models.

``SkillMemory``
    Remembers action sequences that completed a task. Keyboard-only skills
    ("open notepad and save") are replayed with no model call (zero tokens);
    skills with clicks are offered to the model as a hint, because screen
    positions change.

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
    """input(dim, sparse) -> hidden(ReLU) -> logits(len(TIERS)); trained by backprop."""

    def __init__(self, dim: int = 512, hidden: int = 24, lr: float = 0.3, seed: int = 7):
        rnd = random.Random(seed)
        self.dim, self.hidden, self.lr = dim, hidden, lr
        s1 = math.sqrt(2.0 / dim) * 4      # He-style init (inputs are sparse)
        s2 = math.sqrt(2.0 / hidden)
        self.w1 = [[rnd.gauss(0, s1) for _ in range(hidden)] for _ in range(dim)]
        self.b1 = [0.0] * hidden
        self.w2 = [[rnd.gauss(0, s2) for _ in range(len(TIERS))] for _ in range(hidden)]
        self.b2 = [0.0] * len(TIERS)
        self.updates = 0

    def _forward(self, x: Dict[int, float]):
        pre = list(self.b1)
        for i, v in x.items():
            row = self.w1[i]
            for j in range(self.hidden):
                pre[j] += row[j] * v
        h = [p if p > 0 else 0.0 for p in pre]                    # ReLU
        logits = list(self.b2)
        for j, hv in enumerate(h):
            if hv:
                row = self.w2[j]
                for k in range(len(TIERS)):
                    logits[k] += row[k] * hv
        m = max(logits)
        exps = [math.exp(l - m) for l in logits]
        z = sum(exps)
        return pre, h, [e / z for e in exps]

    def predict(self, text: str) -> Dict[str, float]:
        _, _, p = self._forward(featurize(text, self.dim))
        return dict(zip(TIERS, p))

    def train(self, text: str, tier: str, weight: float = 1.0) -> float:
        """One SGD step of cross-entropy loss; returns the loss before the step."""
        x = featurize(text, self.dim)
        pre, h, p = self._forward(x)
        y = TIERS.index(tier)
        loss = -math.log(max(p[y], 1e-9))
        # backprop: dL/dlogits = p - onehot
        dlog = [(p[k] - (1.0 if k == y else 0.0)) * weight for k in range(len(TIERS))]
        dh = [0.0] * self.hidden
        for j in range(self.hidden):
            if h[j]:
                row = self.w2[j]
                for k in range(len(TIERS)):
                    dh[j] += row[k] * dlog[k]
                    row[k] -= self.lr * dlog[k] * h[j]
        for k in range(len(TIERS)):
            self.b2[k] -= self.lr * dlog[k]
        dpre = [dh[j] if pre[j] > 0 else 0.0 for j in range(self.hidden)]   # ReLU'
        for i, v in x.items():
            row = self.w1[i]
            for j in range(self.hidden):
                if dpre[j]:
                    row[j] -= self.lr * dpre[j] * v
        for j in range(self.hidden):
            self.b1[j] -= self.lr * dpre[j]
        self.updates += 1
        return loss

    def to_dict(self) -> Dict[str, Any]:
        return {"dim": self.dim, "hidden": self.hidden, "lr": self.lr, "w1": self.w1,
                "b1": self.b1, "w2": self.w2, "b2": self.b2, "updates": self.updates}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TierNet":
        n = cls(d["dim"], d["hidden"], d["lr"])
        n.w1, n.b1, n.w2, n.b2 = d["w1"], d["b1"], d["w2"], d["b2"]
        n.updates = d.get("updates", 0)
        return n


def normalize_instruction(text: str) -> str:
    t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    t = re.sub(r"\b(please|can you|could you|now|the|a|an)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


KEYBOARD_KINDS = {ActionKind.LAUNCH, ActionKind.KEY, ActionKind.TYPE, ActionKind.WAIT}


@dataclass
class Skill:
    key: str
    instruction: str
    steps: List[Dict[str, Any]]
    keyboard_only: bool
    successes: int = 1
    failures: int = 0
    last_used: float = field(default_factory=time.time)

    def actions(self) -> List[Action]:
        return [Action(ActionKind(s["kind"]), dict(s["params"]), "learned skill")
                for s in self.steps]


class SkillMemory:
    def __init__(self, max_skills: int = 500, max_steps: int = 25):
        self.skills: Dict[str, Skill] = {}
        self.max_skills = max_skills
        self.max_steps = max_steps

    def record_success(self, instruction: str, history: Sequence[ActionResult]) -> Optional[Skill]:
        steps = [r.action for r in history
                 if r.status == ResultStatus.EXECUTED
                 and r.action.kind not in (ActionKind.DONE, ActionKind.ANNOTATE,
                                           ActionKind.ZOOM, ActionKind.ESCALATE)]
        if not steps or len(steps) > self.max_steps:
            return None
        if any(r.status in (ResultStatus.BLOCKED, ResultStatus.FAILED) for r in history):
            return None     # only learn clean runs
        key = normalize_instruction(instruction)
        if not key:
            return None
        rec = [{"kind": a.kind.value,
                "params": a.model_params if a.model_params is not None else a.params}
               for a in steps]
        if key in self.skills and self.skills[key].steps == rec:
            sk = self.skills[key]
            sk.successes += 1
            sk.last_used = time.time()
            return sk
        sk = Skill(key=key, instruction=instruction, steps=rec,
                   keyboard_only=all(a.kind in KEYBOARD_KINDS for a in steps))
        self.skills[key] = sk
        if len(self.skills) > self.max_skills:
            oldest = min(self.skills.values(), key=lambda s: s.last_used)
            del self.skills[oldest.key]
        return sk

    def record_failure(self, instruction: str) -> None:
        sk = self.skills.get(normalize_instruction(instruction))
        if sk:
            sk.failures += 1
            if sk.failures > sk.successes:
                del self.skills[sk.key]     # stopped working: forget it

    def find(self, instruction: str) -> Optional[Skill]:
        return self.skills.get(normalize_instruction(instruction))

    def to_list(self) -> List[Dict[str, Any]]:
        return [asdict(s) for s in self.skills.values()]

    def load_list(self, items: Sequence[Dict[str, Any]]) -> None:
        for d in items:
            self.skills[d["key"]] = Skill(**d)


class Experience:
    """TierNet + SkillMemory + per-tier stats, persisted together."""

    def __init__(self, path: Optional[str] = None, min_examples: int = 8):
        self.path = path
        self.net = TierNet()
        self.skills = SkillMemory()
        self.min_examples = min_examples
        self.stats: Dict[str, Dict[str, int]] = {t: {"ok": 0, "fail": 0} for t in TIERS}
        if path and os.path.exists(path):
            self.load()

    # ── routing ──
    def heuristic(self, instruction: str) -> str:
        return "strong" if (HEAVY_HINTS.search(instruction) or len(instruction) > 220) else "fast"

    def choose_tier(self, instruction: str) -> Tuple[str, Dict[str, float]]:
        guess = self.heuristic(instruction)
        if self.net.updates < self.min_examples:
            return guess, {"heuristic": 1.0}
        p = self.net.predict(instruction)
        # Bias slightly toward the cheap tier; escalation catches mistakes.
        tier = "strong" if p["strong"] > 0.6 else "fast"
        return tier, p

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
            json.dump({"version": 1, "net": self.net.to_dict(), "skills": self.skills.to_list(),
                       "stats": self.stats}, f)
        os.replace(tmp, self.path)

    def load(self) -> None:
        try:
            with open(self.path) as f:
                d = json.load(f)
            self.net = TierNet.from_dict(d["net"])
            self.skills.load_list(d.get("skills", []))
            self.stats.update(d.get("stats", {}))
        except Exception:
            pass    # corrupt or old file: start fresh rather than crash
