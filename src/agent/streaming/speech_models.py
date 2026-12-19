"""
speech_models.py — pick, download and remove on-device speech-to-text models.

    python live_agent.py --speech-models                 # list, with what's installed
    python live_agent.py --install-speech-model small    # download once
    python live_agent.py --voice --whisper-model small   # use it
    python live_agent.py --remove-speech-model small

All run on your computer (faster-whisper): your voice never leaves it. Bigger
models hear better and handle accents and other languages; smaller ones are
faster on a laptop CPU. ``.en`` models are English-only and a bit sharper at it.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass(frozen=True)
class SpeechModel:
    name: str
    size: str
    langs: str
    note: str


CATALOG: List[SpeechModel] = [
    SpeechModel("tiny.en", "75 MB", "English", "fastest; fine for short commands"),
    SpeechModel("base.en", "145 MB", "English", "default: fast and good for commands"),
    SpeechModel("small.en", "465 MB", "English", "better with accents and noise"),
    SpeechModel("distil-small.en", "330 MB", "English", "near small.en accuracy, faster"),
    SpeechModel("base", "145 MB", "99 languages", "fast, any language"),
    SpeechModel("small", "465 MB", "99 languages", "good balance for Hindi, Spanish…"),
    SpeechModel("medium", "1.5 GB", "99 languages", "strong; slow without a GPU"),
    SpeechModel("turbo", "1.6 GB", "99 languages", "large-v3 quality, much faster (GPU recommended)"),
    SpeechModel("large-v3", "3 GB", "99 languages", "most accurate; needs a GPU to feel live"),
    SpeechModel("distil-large-v3.5", "1.5 GB", "English", "large quality in English, faster"),
]


def _fw():
    try:
        from faster_whisper import utils  # type: ignore
        return utils
    except ImportError as e:
        raise RuntimeError("speech models need: pip install faster-whisper") from e


def installed_path(name: str, utils=None) -> Optional[str]:
    utils = utils or _fw()
    try:
        return utils.download_model(name, local_files_only=True)
    except Exception:
        return None


def install(name: str, utils=None) -> str:
    utils = utils or _fw()
    if name not in utils.available_models():
        raise ValueError(f"unknown speech model {name!r}; see --speech-models")
    return utils.download_model(name)


def remove(name: str, utils=None, rmtree: Callable[[str], None] = shutil.rmtree) -> bool:
    """Deletes the downloaded model (the whole cached repo folder)."""
    path = installed_path(name, utils)
    if not path:
        return False
    # .../models--Org--Repo/snapshots/<rev> -> remove the models--Org--Repo folder
    repo = path
    while repo and not os.path.basename(repo).startswith("models--"):
        parent = os.path.dirname(repo)
        if parent == repo:
            repo = path
            break
        repo = parent
    rmtree(repo)
    return True


def table(utils=None) -> str:
    utils = utils or _fw()
    rows = ["  installed  model               size     languages      notes"]
    for m in CATALOG:
        mark = "    ✓    " if installed_path(m.name, utils) else "         "
        rows.append(f"  {mark}  {m.name:<18}  {m.size:<7}  {m.langs:<13}  {m.note}")
    rows.append("\nInstall: python live_agent.py --install-speech-model NAME · "
                "use: --voice --whisper-model NAME")
    return "\n".join(rows)
