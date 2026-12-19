"""Tests for ChatGPT sign-in, accessibility targeting, Background and Private modes,
the full-duplex Live provider, speech models, benchmarks and the desktop app logic."""
import asyncio
import base64
import json
import os
import stat
import sys
import textwrap

import pytest

from src.agent.streaming.a11y import (
    A11yBackend, A11yExecutor, Element, PrivateExecutor, PrivateWindow, find, match_score,
    summarize,
)
from src.agent.streaming.events import Action, ActionKind
from src.agent.streaming.executor import DryRunExecutor
from src.agent.streaming.safety import SafetyGate


# ── ChatGPT through the Codex CLI ──

def fake_codex(tmp_path, body):
    p = tmp_path / "codex"
    p.write_text("#!" + sys.executable + "\n" + textwrap.dedent(body))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="shebang script")
class TestChatGPT:
    def test_reply_comes_from_output_file_and_lockdown_flags(self, tmp_path):
        from src.agent.streaming.chatgpt import chatgpt_complete
        log = tmp_path / "argv.json"
        codex = fake_codex(tmp_path, f"""
            import sys, json
            argv = sys.argv[1:]
            json.dump({{"argv": argv, "stdin": sys.stdin.read()}}, open({str(log)!r}, "w"))
            out = argv[argv.index("-o") + 1]
            open(out, "w").write('{{"actions": [{{"kind": "done"}}]}}')
        """)
        reply = asyncio.run(chatgpt_complete("gpt-x", codex=codex)("SYS", "USER", b"\xff\xd8jpeg"))
        assert json.loads(reply)["actions"][0]["kind"] == "done"
        got = json.loads(log.read_text())
        a = got["argv"]
        assert a[0] == "exec" and "--ephemeral" in a and a[a.index("--sandbox") + 1] == "read-only"
        assert "shell_tool" in a and "apps" in a and "-i" in a and a[a.index("-m") + 1] == "gpt-x"
        assert "SYS" in got["stdin"] and "USER" in got["stdin"]

    def test_not_signed_in_is_an_auth_error(self, tmp_path):
        from src.agent.streaming.chatgpt import chatgpt_complete
        from src.agent.streaming.models import ModelAuthError
        codex = fake_codex(tmp_path, """
            import sys
            sys.stderr.write("Error: Not logged in. Run `codex login`\\n"); sys.exit(1)
        """)
        with pytest.raises(ModelAuthError, match="--login chatgpt"):
            asyncio.run(chatgpt_complete(codex=codex)("s", "u", None))

    def test_login_status(self):
        from src.agent.streaming.chatgpt import login_status

        class R:
            def __init__(self, rc, out):
                self.returncode, self.stdout, self.stderr = rc, out, ""
        assert login_status("codex", run=lambda *a, **k: R(0, "Logged in using ChatGPT")) is True
        assert login_status("codex", run=lambda *a, **k: R(1, "Not logged in")) is False

    def test_make_model_spec(self):
        from src.agent.streaming.models import make_model
        h = make_model("chatgpt:")
        assert h.complete is not None and h.session is None


# ── accessibility tree ──

ELS = [Element("File", "menuitem", (0, 0, 40, 20)),
       Element("Save as", "button", (500, 10, 80, 24)),
       Element("Save", "button", (420, 10, 60, 24)),
       Element("File name", "edit", (100, 300, 300, 24)),
       Element("Send", "button", (700, 10, 60, 24), enabled=False)]


class FakeBackend(A11yBackend):
    available = can_background = True

    def __init__(self, elements=ELS, invoke_ok=True):
        self.els, self.invoke_ok, self.calls = elements, invoke_ok, []

    def elements(self, **kw):
        return self.els

    def invoke(self, el):
        self.calls.append(("invoke", el.name))
        return self.invoke_ok

    def set_text(self, el, text):
        self.calls.append(("set_text", el.name, text))
        return el.role == "edit"

    def element_at(self, x, y):
        return None

    def post_click(self, x, y, double=False, button="left"):
        self.calls.append(("post_click", x, y))
        return True

    def post_text(self, text):
        self.calls.append(("post_text", text))
        return True

    def post_key(self, key):
        self.calls.append(("post_key", key))
        return True


class Rec:
    def __init__(self):
        self.done = []

    async def execute(self, a):
        self.done.append((a.kind.value, dict(a.params)))
        return {"ok": True}


class TestA11y:
    def test_find_prefers_exact_name(self):
        assert find(ELS, "save").name == "Save"
        assert find(ELS, "save as").name == "Save as"
        assert find(ELS, "file", role="edit").name == "File name"
        assert find(ELS, "print") is None
        assert match_score(ELS[4], "send") < 1.0       # disabled counts less

    def test_summary_is_short_and_skips_disabled(self):
        text = summarize(ELS, "Untitled - Notepad")
        assert "button 'Save'" in text and "Send" not in text and "Notepad" in text
        many = [Element(f"Item {i}", "listitem", (0, i, 9, 9)) for i in range(50)]
        assert len(summarize(many, limit=10).split(" · ")) == 10
        assert summarize(ELS * 3).count("'Save as'") == 1      # duplicates listed once

    def test_click_element_invokes_without_mouse(self):
        b, inner = FakeBackend(), Rec()
        out = asyncio.run(A11yExecutor(inner, b).execute(
            Action(ActionKind.CLICK_ELEMENT, {"name": "Save"})))
        assert out["background"] and b.calls == [("invoke", "Save")] and inner.done == []

    def test_click_element_falls_back_to_a_real_click(self):
        b, inner = FakeBackend(invoke_ok=False), Rec()
        a = Action(ActionKind.CLICK_ELEMENT, {"name": "Save"})
        asyncio.run(A11yExecutor(inner, b).execute(a))
        assert inner.done == [("click", {"x": 450, "y": 22})] and a.params["x"] == 450

    def test_unknown_element_says_use_coordinates(self):
        with pytest.raises(RuntimeError, match="coordinates"):
            asyncio.run(A11yExecutor(Rec(), FakeBackend()).execute(
                Action(ActionKind.CLICK_ELEMENT, {"name": "Print"})))

    def test_set_text(self):
        b = FakeBackend()
        out = asyncio.run(A11yExecutor(Rec(), b).execute(
            Action(ActionKind.SET_TEXT, {"name": "File name", "text": "notes.txt"})))
        assert out["background"] and ("set_text", "File name", "notes.txt") in b.calls

    def test_dry_run_touches_nothing(self):
        b = FakeBackend()
        out = asyncio.run(A11yExecutor(Rec(), b, dry_run=True).execute(
            Action(ActionKind.CLICK_ELEMENT, {"name": "Save"})))
        assert out["dry_run"] and b.calls == []

    def test_gate_confirms_sensitive_element_names(self):
        d = asyncio.run(SafetyGate().check(Action(ActionKind.CLICK_ELEMENT, {"name": "Send"})))
        assert d.allowed and d.needs_confirmation

    def test_gate_scans_set_text_for_secrets(self):
        d = asyncio.run(SafetyGate().check(Action(ActionKind.SET_TEXT, {
            "name": "x", "text": "sk-ant-api03-" + "a" * 40})))
        assert d.needs_confirmation or not d.allowed


class TestBackground:
    def run(self, action, b=None):
        b, inner = b or FakeBackend(), Rec()
        out = asyncio.run(A11yExecutor(inner, b, background=True).execute(action))
        return out, b, inner

    def test_click_is_posted_not_moved(self):
        out, b, inner = self.run(Action(ActionKind.CLICK, {"x": 5, "y": 6}))
        assert out["background"] and ("post_click", 5, 6) in b.calls and inner.done == []

    def test_type_and_simple_key(self):
        out, b, _ = self.run(Action(ActionKind.TYPE, {"text": "hi"}))
        assert ("post_text", "hi") in b.calls
        out, b, _ = self.run(Action(ActionKind.KEY, {"key": "enter"}))
        assert ("post_key", "enter") in b.calls

    def test_shortcuts_and_drag_are_refused(self):
        with pytest.raises(RuntimeError, match="real keyboard"):
            self.run(Action(ActionKind.KEY, {"key": "ctrl+s"}))
        with pytest.raises(RuntimeError, match="real mouse"):
            self.run(Action(ActionKind.DRAG, {"x": 1, "y": 1, "to_x": 2, "to_y": 2}))

    def test_loop_does_not_flag_background_clicks_as_human_takeover(self):
        from src.agent.streaming import ScriptedPolicy, Rule, StreamingAgentLoop, SyntheticFrameSource, solid_thumb
        from src.agent.streaming.safety import HumanOverrideMonitor
        det = HumanOverrideMonitor(cursor_reader=lambda: (0, 0))
        policy = ScriptedPolicy([Rule(r"go", [Action(ActionKind.CLICK, {"x": 900, "y": 900})])])
        loop = StreamingAgentLoop(SyntheticFrameSource([solid_thumb(0)]), policy,
                                  executor=A11yExecutor(DryRunExecutor(), FakeBackend(), background=True),
                                  override=det, fps=50, idle_timeout=0.2, max_seconds=3)
        asyncio.run(loop.run("go"))
        assert det.expected != (900, 900)


class TestPrivate:
    def window(self, rect=(100, 50, 400, 300), front=True):
        return PrivateWindow("Notepad", locate=lambda t: (rect, front))

    def test_region_only_when_in_front(self):
        assert self.window().region() == (100, 50, 400, 300)
        assert self.window(front=False).region() is None

    def test_coordinates_offset_and_bounds(self):
        w, inner = self.window(), Rec()
        w.region()
        asyncio.run(PrivateExecutor(inner, w).execute(Action(ActionKind.CLICK, {"x": 10, "y": 20})))
        assert inner.done == [("click", {"x": 110, "y": 70})]
        with pytest.raises(RuntimeError, match="outside"):
            asyncio.run(PrivateExecutor(inner, w).execute(Action(ActionKind.CLICK, {"x": 500, "y": 20})))

    def test_no_switching_apps(self):
        w = self.window()
        w.region()
        for a in (Action(ActionKind.KEY, {"key": "alt+tab"}), Action(ActionKind.LAUNCH, {"name": "chrome"})):
            with pytest.raises(RuntimeError, match="Private mode"):
                asyncio.run(PrivateExecutor(Rec(), w).execute(a))

    def test_blocked_when_not_in_front(self):
        w = self.window(front=False)
        w.region()
        with pytest.raises(RuntimeError, match="not in front"):
            asyncio.run(PrivateExecutor(Rec(), w).execute(Action(ActionKind.CLICK, {"x": 1, "y": 1})))

    def test_screen_source_grabs_only_the_window(self):
        pytest.importorskip("PIL")
        from src.agent.streaming.frames import ScreenFrameSource

        class Shot:
            size = (40, 30)
            bgra = b"\x00" * (40 * 30 * 4)

        class FakeMSS:
            monitors = [None, {"width": 1920, "height": 1080}]
            asked = []

            def grab(self, region):
                self.asked.append(region)
                return Shot()
        src = ScreenFrameSource.__new__(ScreenFrameSource)
        src._sct, src._monitor, src.width, src.height = FakeMSS(), 1, 1920, 1080
        src.region_fn = lambda: (100, 50, 40, 30)
        assert src._grab().size == (40, 30)
        assert src._sct.asked == [{"left": 100, "top": 50, "width": 40, "height": 30}]
        src.region_fn = lambda: None                    # app not in front: blank frame
        img = src._grab()
        assert img.getbbox() is None


# ── full-duplex Live ──

class TestDuplex:
    def provider(self, model="gemini-live-duplex-1"):
        from src.agent.streaming.live import GeminiInteractions
        return GeminiInteractions(model, api_key="k")

    def test_routing(self, monkeypatch):
        from src.agent.streaming.live import GeminiInteractions, GeminiLive, make_provider
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert isinstance(make_provider("gemini-live:gemini-live-duplex-1"), GeminiInteractions)
        assert isinstance(make_provider("gemini-live:gemini-live-1"), GeminiLive)
        assert isinstance(make_provider("gemini-interactions:gemini-live-1"), GeminiInteractions)

    def test_wire_format(self):
        p = self.provider()
        setup = p.setup("SYS", [{"name": "act", "description": "d", "parameters": {}}])[0]
        assert setup["event_type"] == "interaction.create" and setup["store"] is False
        assert setup["tools"][0]["type"] == "function" and p.headers() == {"x-goog-api-key": "k"}
        assert p.audio(b"\x00\x00")["event_type"] == "input.audio.append"
        assert p.frame(b"J")["mime_type"] == "image/jpeg"
        r = p.tool_result("c1", "act", "done")[0]
        assert r["event_type"] == "function_result" and r["call_id"] == "c1" and not r["is_error"]

    def test_parse_events(self):
        p = self.provider()
        pcm = base64.b64encode(b"\x01\x00").decode()
        kinds = []
        for m in ({"event_type": "interaction.created"},
                  {"event_type": "output.audio.append", "data": pcm},
                  {"event_type": "output.transcript.start", "transcript_id": "u", "source": "user"},
                  {"event_type": "output.transcript.delta", "transcript_id": "u", "text": "open ",
                   "transcription_type": "final"},
                  {"event_type": "output.transcript.delta", "transcript_id": "u", "text": "x",
                   "transcription_type": "interim"},
                  {"event_type": "output.transcript.delta", "transcript_id": "u", "text": "notepad"},
                  {"event_type": "output.transcript.stop", "transcript_id": "u"},
                  {"event_type": "function_call", "call_id": "c", "name": "act",
                   "arguments": '{"actions": []}'}):
            kinds += [(e.kind, e.data.get("text") or e.data.get("args")) for e in p.parse(m)]
        assert ("heard", "open notepad") in kinds
        assert ("tool_call", {"actions": []}) in kinds and kinds[0][0] == "ready"

    def test_duplex_keeps_streaming_silence(self):
        from src.agent.streaming.live import LiveSession
        from tests.test_voice_live import FakeTransport

        async def yes(a, r):
            return True
        t = FakeTransport()
        s = LiveSession(self.provider(), t, None, DryRunExecutor(), SafetyGate(), yes,
                        log=lambda x: None)
        s.model_speaking_until = 1e12                   # model talking, mic "closed"
        asyncio.run(s.send_audio(b"\x05\x00" * 4))
        assert base64.b64decode(t.sent[0]["data"]) == b"\x00" * 8


# ── speech models ──

class FakeUtils:
    def __init__(self, tmp):
        self.tmp, self.have = tmp, set()

    def available_models(self):
        return ["tiny.en", "small"]

    def download_model(self, name, local_files_only=False):
        path = os.path.join(self.tmp, f"models--Systran--fw-{name}", "snapshots", "abc")
        if local_files_only and name not in self.have:
            raise FileNotFoundError(name)
        os.makedirs(path, exist_ok=True)
        self.have.add(name)
        return path


class TestSpeechModels:
    def test_install_list_remove(self, tmp_path):
        from src.agent.streaming import speech_models as sm
        u = FakeUtils(str(tmp_path))
        assert "tiny.en" in sm.table(u) and "✓" not in sm.table(u)
        sm.install("tiny.en", u)
        assert "✓" in sm.table(u)
        removed = []
        assert sm.remove("tiny.en", u, rmtree=removed.append)
        assert os.path.basename(removed[0]) == "models--Systran--fw-tiny.en"
        with pytest.raises(ValueError):
            sm.install("huge", u)


# ── benchmarks ──

def test_benchmark_report_renders_from_raw_runs(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "benchmarks"))
    import bench_speed as b
    monkeypatch.setattr(b, "RUNS", str(tmp_path))
    run = {"date": "2026-12-19T00:00:00Z",
           "machine": {"os": "Linux", "python": "3.13", "cpu": "x", "cores": 4},
           "results": {"instant_command_ms": {"median": 0.8, "p95": 1.2, "n": 3},
                       "first_action_ms": {"median": 500.0, "p95": 520.0, "n": 3},
                       "full_reply_ms": {"median": 1250.0, "p95": 1250.0, "n": 1}}}
    (tmp_path / "r.json").write_text(json.dumps(run))
    md = b.render()
    assert "800 µs" in md and "2.5× sooner" in md and "benchmarks/runs/r.json" in md


# ── desktop app logic ──

class TestDesktopApp:
    def test_build_argv(self):
        from src.agent.streaming.desktop_app import Settings, build_argv
        argv = build_argv(Settings(fast="chatgpt:", strong="chatgpt:", execute=True,
                                   background=True, voice=True, private="Notepad"), base=["x"])
        assert argv[:3] == ["x", "--model", "chatgpt:"]
        assert "--execute" in argv and "--background" in argv and "--voice" in argv
        assert argv[argv.index("--private") + 1] == "Notepad"
        live = build_argv(Settings(live="gemini-live:gemini-live-duplex-1", voice=True), base=[])
        assert "--live" in live and "--voice" not in live
        assert build_argv(Settings(demo=True), base=[]) == ["--demo"]

    def test_agent_command(self):
        from src.agent.streaming.desktop_app import agent_command
        assert agent_command(frozen=True, exe="/a/SoftwareBrain") == ["/a/SoftwareBrain", "--agent"]
        cmd = agent_command(frozen=False, exe="py", root="/r")
        assert cmd == ["py", "-u", os.path.join("/r", "live_agent.py")]

    def test_settings_roundtrip(self, tmp_path):
        from src.agent.streaming.desktop_app import Settings
        f = str(tmp_path / "s.json")
        Settings(fast="ollama:x", speak=True).save(f)
        s = Settings.load(f)
        assert s.fast == "ollama:x" and s.speak
        (tmp_path / "bad.json").write_text("{nope")
        assert Settings.load(str(tmp_path / "bad.json")).fast == "claude-code:haiku"

    def test_output_parser_spots_questions(self):
        from src.agent.streaming.desktop_app import OutputParser
        p = OutputParser()
        out = p.feed("> plan: key {}\n\n  ⚠ CONFIRM key {\"key\": \"enter\"}\n    why: send\n"
                     "    allow? [y/N] ")
        assert ("line", "plan: key {}") in out
        assert out[-1][0] == "confirm" and "CONFIRM" in out[-1][1] and "send" in out[-1][1]
        out = p.feed("\n  ❓ the agent asks: your phone number?\n    your answer (Enter to skip): ")
        assert out[-1] == ("ask", "your phone number?")

    def test_agent_process_round_trip(self, tmp_path):
        from src.agent.streaming.desktop_app import AgentProcess
        import threading
        script = tmp_path / "echo.py"
        script.write_text("import sys\nfor l in sys.stdin:\n    print('got', l.strip(), flush=True)\n"
                          "    if l.strip() == '/stop': break\n")
        got, done = [], threading.Event()
        p = AgentProcess([sys.executable, str(script)], got.append, lambda rc: done.set())
        p.send("hello")
        p.stop()
        assert done.wait(5) and "got hello" in "".join(got)

    def test_open_terminal_per_platform(self):
        from src.agent.streaming.desktop_app import open_terminal
        calls = []
        assert open_terminal(["claude", "/login"], "win32", popen=calls.append)
        assert calls[-1][:2] == ["cmd", "/c"]
        assert open_terminal(["claude"], "darwin", popen=calls.append) and calls[-1][0] == "osascript"
        assert open_terminal(["claude"], "linux", popen=calls.append,
                             which=lambda n: n if n == "xterm" else None)
        assert calls[-1][:2] == ["xterm", "-e"]
        assert not open_terminal(["claude"], "linux", popen=calls.append, which=lambda n: None)


def test_doctor_new_checks():
    from src.agent.streaming.doctor import check_chatgpt, check_uiautomation
    assert check_chatgpt(lambda: True).ok
    assert "npm i" in check_chatgpt(lambda: None).fix
    assert check_uiautomation("linux") is None
    assert check_uiautomation("win32", has=lambda m: False).fix == "pip install uiautomation"
