"""What the agent knows about you and has learned, kept between runs.

* facts: things about you (phone, city, notice period...). They come from
  your resume or from asking you once (``ask_user``), then are reused
  without asking again.
* lessons: how-to knowledge (a site's steps, how to tailor a resume for a
  role). They come from the AI advisor (``ask_ai``) or from the agent itself
  (``remember``) and make the next run cheaper.
* applications: every job applied to, so the same job is never applied to
  twice.

Only the parts relevant to the current task go into the prompt, capped in
size, so this costs few tokens.

Everything is stored in plain files under ``~/.software-brain/`` on your PC.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

JOB_WORDS = re.compile(r"\b(job|jobs|apply|applying|application|resume|cv|career|hiring|"
                       r"vacanc|internship|recruit|interview|portal|indeed|naukri|linkedin|"
                       r"glassdoor|monster|form)", re.I)
STOP = {"the", "a", "an", "to", "of", "and", "or", "in", "on", "for", "my", "me", "i", "it",
        "is", "do", "how", "what", "with", "this", "that", "at", "by", "be", "you", "your"}


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9@.+]+", (text or "").lower()))


def _words(text: str) -> set:
    return {w for w in _norm(text).split() if w not in STOP and len(w) > 1}


def _safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 ._-]+", "", name or "").strip(" .")
    return (s or "tailored")[:80]


def read_document(path: str) -> str:
    """Text of a .docx, .pdf, .txt or .md file ('' if it can't be read)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".docx":
            import docx                                  # python-docx
            d = docx.Document(path)
            parts = [p.text for p in d.paragraphs]
            for t in d.tables:
                for row in t.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            return "\n".join(p for p in parts if p.strip())
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join((pg.extract_text() or "") for pg in PdfReader(path).pages)
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return ""


@dataclass
class Knowledge:
    path: str                                   # knowledge.json
    applications_path: str = ""                 # applications.csv
    resumes_dir: str = ""                       # tailored resume copies
    facts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    lessons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    resume_path: str = ""
    resume_text: str = ""
    max_context_chars: int = 2400

    # ── storage ──

    @classmethod
    def open(cls, home: str) -> "Knowledge":
        k = cls(path=os.path.join(home, "knowledge.json"),
                applications_path=os.path.join(home, "applications.csv"),
                resumes_dir=os.path.join(home, "resumes"))
        k.load()
        return k

    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return
        self.facts = d.get("facts", {}) or {}
        self.lessons = d.get("lessons", {}) or {}
        self.resume_path = d.get("resume_path", "") or ""
        if self.resume_path and os.path.exists(self.resume_path):
            self.resume_text = read_document(self.resume_path)

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"facts": self.facts, "lessons": self.lessons,
                       "resume_path": self.resume_path}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    # ── learning ──

    def set_resume(self, path: str) -> bool:
        path = os.path.abspath(os.path.expanduser(path))
        text = read_document(path) if os.path.exists(path) else ""
        if not text.strip():
            return False
        self.resume_path, self.resume_text = path, text
        self.save()
        return True

    def remember(self, key: str, value: str, source: str = "agent", kind: str = "lesson") -> None:
        key, value = (key or "").strip()[:200], (value or "").strip()[:2000]
        if not key or not value:
            return
        store = self.facts if kind == "fact" else self.lessons
        store[key] = {"value": value, "source": source, "ts": time.time()}
        self.save()

    def recall(self, question: str, kind: Optional[str] = None) -> Optional[str]:
        """The stored answer to this exact question (ignoring case/punctuation)."""
        q = _norm(question)
        stores = [self.facts, self.lessons] if kind is None else \
            [self.facts if kind == "fact" else self.lessons]
        for store in stores:
            for k, v in store.items():
                if _norm(k) == q:
                    return v["value"]
        return None

    # ── applications ──

    def applications(self) -> List[Dict[str, str]]:
        try:
            with open(self.applications_path, encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        except OSError:
            return []

    def already_applied(self, company: str, role: str = "", url: str = "") -> bool:
        c, r, u = _norm(company), _norm(role), (url or "").strip().lower()
        for a in self.applications():
            if u and a.get("url", "").strip().lower() == u:
                return True
            if c and _norm(a.get("company", "")) == c and (not r or _norm(a.get("role", "")) == r):
                return True
        return False

    def log_application(self, company: str, role: str, url: str = "", status: str = "applied",
                        resume: str = "", notes: str = "") -> str:
        if not self.applications_path:
            return "not saved"
        if self.already_applied(company, role, url) and status == "applied":
            return f"already in the tracker: {company} - {role}"
        new = not os.path.exists(self.applications_path)
        os.makedirs(os.path.dirname(self.applications_path) or ".", exist_ok=True)
        with open(self.applications_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["date", "company", "role", "url", "status",
                                              "resume", "notes"])
            if new:
                w.writeheader()
            w.writerow({"date": time.strftime("%Y-%m-%d %H:%M"), "company": company,
                        "role": role, "url": url, "status": status, "resume": resume,
                        "notes": notes})
        return f"logged: {company} - {role} ({status})"

    def prepare_resume(self, name: str) -> str:
        """Copy the base resume to resumes/<name>.<ext> (never edits the original)."""
        if not self.resume_path or not os.path.exists(self.resume_path):
            raise FileNotFoundError("no resume set: start with --resume PATH")
        ext = os.path.splitext(self.resume_path)[1]
        os.makedirs(self.resumes_dir, exist_ok=True)
        dest = os.path.join(self.resumes_dir, _safe_name(name) + ext)
        n = 2
        while os.path.exists(dest):
            dest = os.path.join(self.resumes_dir, f"{_safe_name(name)} ({n}){ext}")
            n += 1
        shutil.copy2(self.resume_path, dest)
        return dest

    # ── prompt context ──

    def context(self, instruction: str) -> str:
        """The few things worth telling the model for this task, size-capped."""
        words = _words(instruction)
        jobby = bool(JOB_WORDS.search(instruction or ""))
        out: List[str] = []

        if self.facts:
            fl = "; ".join(f"{k}: {v['value']}" for k, v in list(self.facts.items())[:40])
            out.append(f"KNOWN FACTS ABOUT THE USER (use these, don't ask again): {fl}")

        scored = []
        for k, v in self.lessons.items():
            score = len(words & _words(k + " " + v["value"]))
            if score:
                scored.append((score, v.get("ts", 0), k, v["value"]))
        scored.sort(reverse=True)
        if scored:
            out.append("LESSONS YOU LEARNED BEFORE (follow them):\n" + "\n".join(
                f"- {k}: {v}" for _, _, k, v in scored[:6]))

        if jobby:
            if self.resume_text:
                out.append(f"USER'S RESUME ({os.path.basename(self.resume_path)}), the only "
                           f"source of their experience and skills:\n{self.resume_text[:1800]}")
            else:
                out.append("NO RESUME ON FILE: ask_user for anything about their experience.")
            apps = self.applications()
            if apps:
                out.append(f"ALREADY APPLIED ({len(apps)}; never apply to these again): " +
                           "; ".join(f"{a.get('company')} - {a.get('role')}"
                                     for a in apps[-40:]))

        text = "\n".join(out)
        if len(text) > self.max_context_chars + (1800 if jobby else 0):
            text = text[: self.max_context_chars + (1800 if jobby else 0)] + " …"
        return text
