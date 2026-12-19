# Benchmarks

How fast Software Brain's own machinery is. Measured offline with no model, no network and no key, so these are the overhead the agent adds; a model call adds its own time to first token on top. Rendered from the raw runs in [`benchmarks/runs/`](benchmarks/runs/) by `python benchmarks/bench_speed.py`.

Latest run: 2026-12-19T19:04:58Z on Linux 6.18.44-fc-v3140, 4 cores, Python 3.13.18 ([raw](benchmarks/runs/2026-12-19T19-04-58Z-linux.json)).

| Step | Median | p95 |
|---|---:|---:|
| Instant command, request → first action done (no model) | 636 µs | 979 µs |
| Model reply streaming at 50 tok/s → first action done | 518.9 ms | 525.1 ms |
| …when a classic loop could start (whole reply received) | 1.25 s | 1.25 s |
| Safety gate, one check | 4 µs | 7 µs |
| Safety gate with the security kernel, one check | 125 µs | 173 µs |
| Screen change detection, one frame | 75 µs | 818 µs |
| Action parser, one streamed chunk | 1 µs | 5 µs |
| Find a named button among 300 app elements | 984 µs | 1.4 ms |
| On-device speech to text, 2.5 s command (tiny.en, CPU) | 325.6 ms | 343.9 ms |

With a streamed reply, the first action runs after 518.9 ms, while a loop that waits for the whole reply could only start after 1.25 s: **2.4× sooner**, for the same model.

## Run it yourself

```bash
python benchmarks/bench_speed.py
```

Add `--stt` to include on-device speech to text (needs faster-whisper and espeak-ng). Every run is saved to `benchmarks/runs/` and this page is rebuilt from all of them.

