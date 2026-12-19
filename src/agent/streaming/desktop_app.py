"""
desktop_app.py — Software Brain as a desktop app: no terminal needed.

    python app.py                       # from source
    SoftwareBrain.exe / .app            # from the Releases page

A small window: pick your models, switch on voice, Live, Background, Private or
Guide, sign in with ChatGPT or Claude in one click, type or talk, watch what it
does, and answer its "allow?" questions with Yes / No buttons. Under the hood it
runs the same agent as live_agent.py (same safety gate, same Esc-twice stop).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Tuple

APP_DIR = os.path.join(os.path.expanduser("~"), ".software-brain")
SETTINGS_FILE = os.path.join(APP_DIR, "app.json")

MODEL_PRESETS = [
    "claude-code:haiku", "claude-code:sonnet", "claude-code:opus", "chatgpt:",
    "gemini:gemini-flash-latest", "anthropic:claude-haiku-5-5", "anthropic:claude-sonnet-5-5",
    "ollama:qwen2.5vl", "compat:<model>",
]
LIVE_PRESETS = ["", "gemini-live:gemini-live-1", "gemini-live:gemini-live-duplex-1",
                "openai-realtime:gpt-realtime"]


@dataclass
class Settings:
    fast: str = "claude-code:haiku"
    strong: str = "claude-code:opus"
    execute: bool = False           # off = dry run: plans only
    background: bool = False
    guide: bool = False
    speak: bool = False
    voice: bool = False
    listen: str = "push"            # push | wake | always
    voice_language: str = "en"
    whisper_model: str = "base.en"
    live: str = ""
    private: str = ""
    camera: bool = False
    demo: bool = False
    extra: List[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str = SETTINGS_FILE) -> "Settings":
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except Exception:
            return cls()

    def save(self, path: str = SETTINGS_FILE) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


def agent_command(frozen: Optional[bool] = None, exe: str = sys.executable,
                  root: Optional[str] = None) -> List[str]:
    """How to start the agent: the bundled app runs itself with --agent."""
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    if frozen:
        return [exe, "--agent"]
    root = root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    return [exe, "-u", os.path.join(root, "live_agent.py")]


def build_argv(s: Settings, base: Optional[List[str]] = None) -> List[str]:
    argv = list(base if base is not None else agent_command())
    if s.demo:
        argv.append("--demo")
    elif s.fast == s.strong:
        argv += ["--model", s.fast]
    else:
        argv += ["--fast", s.fast, "--strong", s.strong]
    if s.execute:
        argv.append("--execute")
    if s.background:
        argv.append("--background")
    if s.guide:
        argv.append("--guide")
    if s.speak:
        argv.append("--speak")
    if s.live:
        argv += ["--live", s.live]
    elif s.voice:
        argv += ["--voice", "--listen", s.listen, "--voice-language", s.voice_language,
                 "--whisper-model", s.whisper_model]
    if s.private.strip():
        argv += ["--private", s.private.strip()]
    if s.camera:
        argv.append("--camera")
    return argv + list(s.extra)


CONFIRM_RE = re.compile(r"allow\? \[y/N\] ?$")
ASK_RE = re.compile(r"your answer \(Enter to skip\): ?$")


class OutputParser:
    """Splits the agent's output into lines, and spots questions waiting for you."""

    def __init__(self):
        self.buf = ""
        self.recent: List[str] = []

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self.buf += chunk
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.rstrip("\r")
            if line.strip() in (">", ""):
                continue
            line = re.sub(r"^> ", "", line)
            self.recent = (self.recent + [line])[-6:]
            out.append(("line", line))
        tail = self.buf
        if CONFIRM_RE.search(tail):
            what = " ".join(l.strip() for l in self.recent[-2:])
            out.append(("confirm", (what + " " + tail.replace("allow? [y/N]", "")).strip()))
            self.buf = ""
        elif ASK_RE.search(tail):
            q = next((l for l in reversed(self.recent) if "asks:" in l), tail)
            out.append(("ask", q.split("asks:", 1)[-1].strip()))
            self.buf = ""
        return out


class AgentProcess:
    """Runs the agent; feeds it lines; hands its output to ``on_output``."""

    def __init__(self, argv: List[str], on_output: Callable[[str], None],
                 on_exit: Callable[[int], None], popen=subprocess.Popen):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   PYTHONWARNINGS="ignore")            # library warnings aren't for the user
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=env, creationflags=flags, bufsize=0)
        self.on_output, self.on_exit = on_output, on_exit
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            data = self.proc.stdout.read1(4096) if hasattr(self.proc.stdout, "read1") \
                else self.proc.stdout.read(1)
            if not data:
                break
            self.on_output(dec.decode(data))
        self.on_exit(self.proc.wait())

    def send(self, line: str) -> None:
        try:
            self.proc.stdin.write((line + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except Exception:
            pass

    def stop(self) -> None:
        self.send("/stop")
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    @property
    def running(self) -> bool:
        return self.proc.poll() is None


def open_terminal(command: List[str], platform: str = sys.platform,
                  popen=subprocess.Popen, which=shutil.which) -> bool:
    """Runs ``command`` in a new terminal window (for sign-ins that need one)."""
    cmd = " ".join(command)
    try:
        if platform.startswith("win"):
            popen(["cmd", "/c", "start", "Software Brain sign-in", "cmd", "/k", cmd])
        elif platform == "darwin":
            popen(["osascript", "-e", f'tell application "Terminal" to do script "{cmd}"'])
        else:
            for term in (["x-terminal-emulator", "-e"], ["gnome-terminal", "--"],
                         ["konsole", "-e"], ["xterm", "-e"]):
                if which(term[0]):
                    popen(term + command)
                    break
            else:
                return False
        return True
    except Exception:
        return False


# ── the window ───────────────────────────────────────────────────────────

BG, PANEL, FG, MUTED, ACCENT, OK, WARN = ("#0d1020", "#161a30", "#e8eaf6", "#8a90b8",
                                          "#7c5cff", "#3ddc97", "#ffb84d")


class App:  # pragma: no cover - needs a display
    def __init__(self, root=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        if sys.platform.startswith("win"):
            try:                                        # sharp text on high-DPI screens
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        self.root = root or tk.Tk()
        scale = os.environ.get("SB_UI_SCALE")
        if scale:
            self.root.tk.call("tk", "scaling", float(scale))
        self.root.title("Software Brain")
        w, h = (int(v * float(os.environ.get("SB_UI_SCALE", 1.33)) / 1.33) for v in (1040, 700))
        self.root.geometry(f"{w}x{h}")
        self.root.minsize(900, 560)
        self.root.configure(bg=BG)
        self.s = Settings.load()
        self.agent: Optional[AgentProcess] = None
        self.parser = OutputParser()
        self._style()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def _style(self):
        st = self.ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL)
        st.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 10))
        st.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 9))
        st.configure("Title.TLabel", font=("Segoe UI Semibold", 18))
        k = float(self.root.tk.call("tk", "scaling")) / 1.33      # 1.0 on a normal screen
        st.configure("TCheckbutton", background=BG, foreground=FG, indicatorsize=int(13 * k),
                     indicatorbackground=PANEL, indicatorforeground=ACCENT, indicatormargin=int(4 * k))
        st.map("TCheckbutton", background=[("active", BG)],
               indicatorbackground=[("selected", PANEL), ("active", "#24294a")])
        st.configure("TButton", background=PANEL, foreground=FG, padding=6, borderwidth=0)
        st.map("TButton", background=[("active", "#24294a")])
        st.configure("Accent.TButton", background=ACCENT, foreground="white")
        st.map("Accent.TButton", background=[("active", "#9277ff")])
        st.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG,
                     arrowsize=int(13 * k), arrowcolor=FG, padding=int(3 * k))
        st.configure("TEntry", padding=int(3 * k))
        st.configure("TEntry", fieldbackground=PANEL, foreground=FG)

    def _build(self):
        tk, ttk, s = self.tk, self.ttk, self.s
        top = ttk.Frame(self.root, padding=(16, 12))
        top.pack(fill="x")
        ttk.Label(top, text="Software Brain", style="Title.TLabel").pack(side="left")
        self.status = ttk.Label(top, text="● stopped", style="Muted.TLabel")
        self.status.pack(side="left", padx=12)
        self.start_btn = ttk.Button(top, text="Start", style="Accent.TButton", command=self.toggle)
        self.start_btn.pack(side="right")
        ttk.Button(top, text="Check setup", command=self.doctor).pack(side="right", padx=6)
        ttk.Button(top, text="Sign in with ChatGPT", command=self.login_chatgpt).pack(side="right")
        ttk.Button(top, text="Sign in to Claude", command=self.login_claude).pack(side="right", padx=6)

        opts = ttk.Frame(self.root, padding=(16, 0))
        opts.pack(fill="x")
        self.v = {}

        def combo(row, col, label, key, values, width=26):
            ttk.Label(opts, text=label, style="Muted.TLabel").grid(row=row, column=col, sticky="w", padx=(0, 6))
            var = tk.StringVar(value=getattr(s, key))
            ttk.Combobox(opts, textvariable=var, values=values, width=width).grid(
                row=row, column=col + 1, sticky="w", pady=3, padx=(0, 18))
            self.v[key] = var

        combo(0, 0, "Fast model", "fast", MODEL_PRESETS)
        combo(0, 2, "Strong model", "strong", MODEL_PRESETS)
        combo(1, 0, "Live voice model", "live", LIVE_PRESETS)
        ttk.Label(opts, text="Private: only this app", style="Muted.TLabel").grid(row=1, column=2, sticky="w")
        self.v["private"] = tk.StringVar(value=s.private)
        ttk.Entry(opts, textvariable=self.v["private"], width=28).grid(row=1, column=3, sticky="w")

        checks = ttk.Frame(self.root, padding=(16, 8))
        checks.pack(fill="x")
        for i, (key, label) in enumerate( (("execute", "Really click and type"), ("background", "Background (keep my mouse)"),
                           ("voice", "Voice (hold Ctrl+Space)"), ("speak", "Speak replies"),
                           ("guide", "Guide (never clicks)"), ("camera", "Hand pointing"),
                           ("demo", "Demo (no model)"))):
            var = tk.BooleanVar(value=getattr(s, key))
            ttk.Checkbutton(checks, text=label, variable=var).grid(
                row=i // 4, column=i % 4, sticky="w", padx=(0, 22), pady=2)
            self.v[key] = var

        self.log = tk.Text(self.root, bg=PANEL, fg=FG, insertbackground=FG, relief="flat",
                           font=("Consolas", 10), wrap="word", padx=12, pady=10)
        self.log.pack(fill="both", expand=True, padx=16, pady=(4, 8))
        self.log.tag_configure("ok", foreground=OK)
        self.log.tag_configure("warn", foreground=WARN)
        self.log.tag_configure("muted", foreground=MUTED)
        self._write("Pick your models and press Start. Type what you want done below.\n"
                    "Esc twice or moving the mouse stops it. Nothing is clicked until "
                    "'Really click and type' is on.\n", "muted")

        bottom = ttk.Frame(self.root, padding=(16, 0, 16, 14))
        bottom.pack(fill="x")
        self.cmd = tk.StringVar()
        entry = ttk.Entry(bottom, textvariable=self.cmd, font=("Segoe UI", 11))
        entry.pack(side="left", fill="x", expand=True, ipady=6)
        entry.bind("<Return>", lambda e: self.send())
        ttk.Button(bottom, text="Send", style="Accent.TButton", command=self.send).pack(side="left", padx=6)
        ttk.Button(bottom, text="Pause", command=lambda: self._cmd("/pause")).pack(side="left")
        ttk.Button(bottom, text="Resume", command=lambda: self._cmd("/resume")).pack(side="left", padx=6)

    # actions
    def _collect(self) -> Settings:
        for k, var in self.v.items():
            setattr(self.s, k, var.get())
        self.s.save()
        return self.s

    def toggle(self):
        if self.agent and self.agent.running:
            self.agent.stop()
            return
        argv = build_argv(self._collect())
        shown = argv[2:] if getattr(sys, "frozen", False) else argv[3:]
        self._write("$ software-brain " + " ".join(shown) + "\n", "muted")
        self.parser = OutputParser()
        self.agent = AgentProcess(argv, lambda t: self.root.after(0, self._on_output, t),
                                  lambda rc: self.root.after(0, self._on_exit, rc))
        self.status.configure(text="● running" + ("" if self.s.execute else " (dry run)"))
        self.start_btn.configure(text="Stop")

    def _on_output(self, text: str):
        for kind, payload in self.parser.feed(text):
            if kind == "line":
                tag = "ok" if "✓" in payload or "executed" in payload else \
                      "warn" if any(m in payload for m in ("⚠", "✗", "blocked")) else None
                self._write(payload + "\n", tag)
            elif kind == "confirm":
                from tkinter import messagebox
                yes = messagebox.askyesno("Software Brain wants to…", payload + "\n\nAllow it?",
                                          icon="warning", default="no")
                self.agent.send("y" if yes else "n")
                self._write(f"  → you said {'yes' if yes else 'no'}\n", "muted")
            elif kind == "ask":
                from tkinter import simpledialog
                ans = simpledialog.askstring("Software Brain asks", payload) or ""
                self.agent.send(ans)

    def _on_exit(self, rc: int):
        self.status.configure(text=f"● stopped (exit {rc})")
        self.start_btn.configure(text="Start")

    def _cmd(self, line: str):
        if self.agent and self.agent.running:
            self.agent.send(line)

    def send(self):
        text = self.cmd.get().strip()
        if not text:
            return
        if not (self.agent and self.agent.running):
            self.toggle()
        self.agent.send(text)
        self._write(f"> {text}\n", "ok")
        self.cmd.set("")

    def _run_and_show(self, argv: List[str], title: str):
        self._write(f"{title}…\n", "muted")

        def work():
            try:
                r = subprocess.run(argv, capture_output=True, text=True, timeout=600,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                out = (r.stdout + r.stderr).strip()
            except Exception as e:
                out = f"✗ {e}"
            self.root.after(0, self._write, out + "\n")
        threading.Thread(target=work, daemon=True).start()

    def doctor(self):
        self._run_and_show(agent_command() + ["--doctor", "--ping"], "Checking this computer")

    def login_chatgpt(self):
        from .chatgpt import codex_path
        if not codex_path():
            self._write("Install the Codex CLI first (needs Node.js):  npm i -g @openai/codex\n", "warn")
            return
        self._run_and_show([codex_path(), "login"], "Opening the ChatGPT sign-in in your browser")
        self.v["fast"].set("chatgpt:")
        self.v["strong"].set("chatgpt:")

    def login_claude(self):
        claude = shutil.which("claude")
        if not claude:
            self._write("Install Claude Code first:  npm i -g @anthropic-ai/claude-code\n", "warn")
            return
        if open_terminal([claude, "/login"]):
            self._write("A terminal opened: finish the Claude sign-in there, then close it.\n", "muted")
        else:
            self._write("Open a terminal and run: claude, then type /login\n", "warn")

    def _write(self, text: str, tag: Optional[str] = None):
        self.log.insert("end", text, tag or ())
        self.log.see("end")

    def quit(self):
        if self.agent and self.agent.running:
            self.agent.stop()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--agent"]:                     # the bundled app running the agent
        import asyncio
        sys.argv = [sys.argv[0]] + argv[1:]
        import live_agent
        try:
            return asyncio.run(live_agent.main()) or 0
        except KeyboardInterrupt:
            return 130
    try:
        App().run()
    except Exception as e:                          # no display / no Tk
        print(f"Software Brain app could not open a window: {e}\n"
              f"Use the terminal version instead: python live_agent.py")
        return 1
    return 0
