"""
bench_speed.py — how fast Software Brain's own machinery is, measured offline.

    python benchmarks/bench_speed.py              # run, save a raw run, re-render BENCHMARKS.md
    python benchmarks/bench_speed.py --render     # only re-render BENCHMARKS.md from saved runs

No model, no network, no key: every number here is the agent's own overhead,
so it is the floor under any model's time. A model call adds its own time to
first token (typically 0.3–3 s depending on the provider) on top of these.

What is measured (median and p95 of many repetitions):
  instant_command_ms   request typed -> first action executed, end to end through the
                       loop, safety gate and executor, for "open notepad" (no model)
  first_action_ms      model reply streaming at 50 tokens/s -> first action executed;
                       compare with full_reply_ms, when a classic loop could start
  gate_check_ms        one safety-gate check (no security kernel)
  gate_kernel_ms       one safety-gate check with the security kernel
  frame_diff_ms        change detection on one screen thumbnail
  parser_chunk_ms      incremental action parser, per streamed chunk
  element_find_ms      finding a named button among 300 accessibility elements
  speech_to_text_ms    (with --stt) 2.5 s spoken command -> text, tiny.en on CPU
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.agent.streaming import (  # noqa: E402
    Action, ActionKind, InstantCommands, InstantPolicy, ModelStreamingPolicy, SafetyGate,
    StreamingAgentLoop, SyntheticFrameSource, solid_thumb,
)
from src.agent.streaming.a11y import Element, find  # noqa: E402
from src.agent.streaming.events import Frame, LoopEventType  # noqa: E402
from src.agent.streaming.frames import THUMB_H, THUMB_W, FrameDiffer  # noqa: E402
from src.agent.streaming.policy import IncrementalActionParser  # noqa: E402

RUNS = os.path.join(ROOT, "benchmarks", "runs")
REPORT = os.path.join(ROOT, "BENCHMARKS.md")
REPLY = ('{"actions": [{"kind": "click", "params": {"x": 640, "y": 80}, "rationale": "focus the '
         'address bar"}, {"kind": "type", "params": {"text": "weather in Mumbai"}, "rationale": '
         '"search"}, {"kind": "key", "params": {"key": "enter"}, "rationale": "run it"}]}')


def stats(xs):
    xs = sorted(xs)
    return {"median": round(statistics.median(xs), 3),
            "p95": round(xs[min(len(xs) - 1, int(len(xs) * 0.95))], 3), "n": len(xs)}


def timeit(fn, n):
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


async def _loop_until_first_action(policy, instruction) -> float:
    t = {}
    start = time.perf_counter()

    def on_event(ev):
        if ev.type == LoopEventType.ACTION_RESULT and "first" not in t:
            t["first"] = time.perf_counter()

    loop = StreamingAgentLoop(SyntheticFrameSource([solid_thumb(0)]), policy, fps=60,
                              idle_timeout=0.05, max_seconds=5, on_event=on_event,
                              preview_delay=0)
    await loop.run(instruction)
    return (t.get("first", time.perf_counter()) - start) * 1000


async def _no_model(system, user, image):
    raise RuntimeError("the instant path must not call a model")
    yield ""                                     # pragma: no cover


def bench_instant(n):
    out = []
    for _ in range(n):
        policy = InstantPolicy(ModelStreamingPolicy(stream=_no_model),
                               InstantCommands(apps=["notepad"]))
        out.append(asyncio.run(_loop_until_first_action(policy, "open notepad")))
    return out


def bench_streamed_model(n, tokens_per_s=50.0):
    chunk = 4                                   # ~1 token per 4 characters
    delay = 1.0 / tokens_per_s
    full = len(REPLY) / chunk * delay * 1000

    async def stream(system, user, image):
        if "RECENT RESULTS" in user:
            yield '{"actions": [{"kind": "done"}]}'
            return
        for i in range(0, len(REPLY), chunk):
            await asyncio.sleep(delay)
            yield REPLY[i:i + chunk]

    out = []
    for _ in range(n):
        out.append(asyncio.run(_loop_until_first_action(
            ModelStreamingPolicy(stream=stream), "search the weather in Mumbai")))
    return out, full


def bench_gate(n, kernel=False):
    k = None
    if kernel:
        from src.agent.security.security_kernel import SecurityKernel
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            k = SecurityKernel()
    gate = SafetyGate(kernel=k)
    a = Action(ActionKind.CLICK, {"x": 10, "y": 10}, "open the file menu")

    async def many():
        out = []
        for _ in range(n):
            t0 = time.perf_counter()
            await gate.check(a)
            out.append((time.perf_counter() - t0) * 1000)
        return out
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return asyncio.run(many())


def bench_frame_diff(n):
    d = FrameDiffer()
    frames = [Frame(seq=i, ts=i * 0.1, width=1920, height=1080,
                    thumb=bytes([(i * 37 + j) % 256 for j in range(THUMB_W * THUMB_H)]),
                    thumb_w=THUMB_W, thumb_h=THUMB_H) for i in range(8)]
    i = [0]

    def one():
        d.process(frames[i[0] % 8])
        i[0] += 1
    return timeit(one, n)


def bench_parser(n):
    chunks = [REPLY[i:i + 4] for i in range(0, len(REPLY), 4)]
    out = []
    for _ in range(max(1, n // len(chunks))):
        p = IncrementalActionParser()
        for c in chunks:
            t0 = time.perf_counter()
            p.feed(c)
            out.append((time.perf_counter() - t0) * 1000)
    return out


def bench_find(n):
    els = [Element(f"Item {i}", "listitem", (0, i * 20, 200, 20)) for i in range(299)]
    els.append(Element("Save as", "button", (500, 10, 80, 24)))
    return timeit(lambda: find(els, "save as"), n)


def bench_stt(n):
    import subprocess, tempfile, wave
    from src.agent.streaming.live import resample16
    from src.agent.streaming.voice import FasterWhisperTranscriber
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "c.wav")
        subprocess.run(["espeak-ng", "-s", "150", "-w", wav, "open notepad and type hello"],
                       check=True)
        w = wave.open(wav)
        pcm = resample16(w.readframes(w.getnframes()), w.getframerate(), 16000)
    t = FasterWhisperTranscriber("tiny.en", device="cpu")
    t.transcribe(pcm, 16000)            # warm up
    return timeit(lambda: t.transcribe(pcm, 16000), n)


def run(args) -> dict:
    res = {}
    print("instant command…"); res["instant_command_ms"] = stats(bench_instant(args.n_loop))
    print("streamed model…")
    fa, full = bench_streamed_model(args.n_loop)
    res["first_action_ms"] = stats(fa)
    res["full_reply_ms"] = {"median": round(full, 1), "p95": round(full, 1), "n": 1}
    print("gate…"); res["gate_check_ms"] = stats(bench_gate(args.n))
    res["gate_kernel_ms"] = stats(bench_gate(max(50, args.n // 10), kernel=True))
    print("frames…"); res["frame_diff_ms"] = stats(bench_frame_diff(args.n))
    res["parser_chunk_ms"] = stats(bench_parser(args.n))
    res["element_find_ms"] = stats(bench_find(args.n))
    if args.stt:
        print("speech to text…"); res["speech_to_text_ms"] = stats(bench_stt(10))
    return {"date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "machine": {"os": f"{platform.system()} {platform.release()}",
                        "python": platform.python_version(), "cpu": platform.processor() or
                        platform.machine(), "cores": os.cpu_count()},
            "results": res}


LABELS = [
    ("instant_command_ms", "Instant command, request → first action done (no model)"),
    ("first_action_ms", "Model reply streaming at 50 tok/s → first action done"),
    ("full_reply_ms", "…when a classic loop could start (whole reply received)"),
    ("gate_check_ms", "Safety gate, one check"),
    ("gate_kernel_ms", "Safety gate with the security kernel, one check"),
    ("frame_diff_ms", "Screen change detection, one frame"),
    ("parser_chunk_ms", "Action parser, one streamed chunk"),
    ("element_find_ms", "Find a named button among 300 app elements"),
    ("speech_to_text_ms", "On-device speech to text, 2.5 s command (tiny.en, CPU)"),
]


def render() -> str:
    runs = []
    for f in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        if f.endswith(".json"):
            with open(os.path.join(RUNS, f), encoding="utf-8") as fh:
                runs.append((f, json.load(fh)))
    lines = ["# Benchmarks", "",
             "How fast Software Brain's own machinery is. Measured offline with no model, no "
             "network and no key, so these are the overhead the agent adds; a model call adds "
             "its own time to first token on top. Rendered from the raw runs in "
             "[`benchmarks/runs/`](benchmarks/runs/) by `python benchmarks/bench_speed.py`.", ""]
    if not runs:
        return "\n".join(lines + ["No runs yet."]) + "\n"
    name, latest = runs[-1]
    m = latest["machine"]
    lines += [f"Latest run: {latest['date']} on {m['os']}, {m['cores']} cores, Python "
              f"{m['python']} ([raw]({'benchmarks/runs/' + name})).", "",
              "| Step | Median | p95 |", "|---|---:|---:|"]
    for key, label in LABELS:
        r = latest["results"].get(key)
        if r:
            lines.append(f"| {label} | {_fmt(r['median'])} | {_fmt(r['p95'])} |")
    fa, full = latest["results"].get("first_action_ms"), latest["results"].get("full_reply_ms")
    if fa and full:
        lines += ["", f"With a streamed reply, the first action runs after "
                  f"{_fmt(fa['median'])}, while a loop that waits for the whole reply could only "
                  f"start after {_fmt(full['median'])}: **{full['median'] / max(fa['median'], 1e-6):.1f}× "
                  f"sooner**, for the same model."]
    lines += ["", "## Run it yourself", "", "```bash", "python benchmarks/bench_speed.py",
              "```", "", "Add `--stt` to include on-device speech to text (needs faster-whisper "
              "and espeak-ng). Every run is saved to `benchmarks/runs/` and this page is "
              "rebuilt from all of them.", ""]
    if len(runs) > 1:
        lines += ["## All runs", "", "| Run | Machine | Instant command | First action |",
                  "|---|---|---:|---:|"]
        for f, r in runs:
            res = r["results"]
            lines.append(f"| [{r['date']}](benchmarks/runs/{f}) | {r['machine']['os']} | "
                         f"{_fmt(res['instant_command_ms']['median'])} | "
                         f"{_fmt(res['first_action_ms']['median'])} |")
    return "\n".join(lines) + "\n"


def _fmt(ms: float) -> str:
    if ms >= 1000:
        return f"{ms / 1000:.2f} s"
    if ms >= 1:
        return f"{ms:.1f} ms"
    return f"{ms * 1000:.0f} µs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="only rebuild BENCHMARKS.md")
    ap.add_argument("--stt", action="store_true", help="also time on-device speech to text")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-loop", type=int, default=30)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if not args.render:
        data = run(args)
        print(json.dumps(data["results"], indent=2))
        if not args.no_save:
            os.makedirs(RUNS, exist_ok=True)
            name = data["date"].replace(":", "-") + f"-{platform.system().lower()}.json"
            with open(os.path.join(RUNS, name), "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(render())
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
