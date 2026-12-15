<p align="center">
  <img src="assets/banner.jpg" alt="Software Brain: an open-source AI agent that sees your screen and uses your computer for you" width="100%">
</p>

<p align="center">
  <b>Say it. It does it.</b><br>
  An open-source AI agent that sees your screen and uses your computer for you, while you watch every move.<br>
  Runs on Claude (including your Claude Code subscription), GPT, Gemini, or free on your PC with Ollama.
</p>

<p align="center">
  <a href="https://github.com/Soulfullmens/software-brain/actions/workflows/tests.yml"><img src="https://github.com/Soulfullmens/software-brain/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Windows%20%7C%20macOS%20%7C%20Linux-supported-informational" alt="Windows, macOS, Linux">
  <a href="https://github.com/Soulfullmens/software-brain/stargazers"><img src="https://img.shields.io/github/stars/Soulfullmens/software-brain?style=social" alt="GitHub stars"></a>
</p>

<!-- DEMO: replace this comment with a 30–60 s screen recording, e.g.
<p align="center"><img src="assets/demo.gif" alt="Software Brain finding and playing a free movie" width="100%"></p>
-->

```text
# example session (illustrative)
> i wanna watch a top rated horror movie, find one that's free and play it
  plan: launch {"name": "chrome"}             # nothing open yet
  plan: type  "highest rated horror movies free to stream"
  plan: key   ctrl+w                          # a pop-up ad opened, closed it
  plan: click (264, 176)                      # press play on Tubi
  ✓ done: playing a top-rated horror movie on Tubi (free, legal)
```

## Why Software Brain?

Most computer-use agents work in turns: take a screenshot, wait for the model, click, take another
screenshot. Software Brain runs **watching, listening, thinking and acting at the same time**,
so it starts working while you are still typing or talking, and it never pays for a model call
when the screen hasn't changed.

| | |
|---|---|
| 🧠 **Any brain** | Claude Code subscription, Claude/GPT/Gemini API keys, or **free and local** with Ollama. Cheap model for clicks, strong model for big tasks, switched automatically. |
| ⚡ **Streaming loop** | Actions run the moment the model writes them. Simple commands (“open notepad”, “ctrl+s”) run instantly with **no AI call**. Repeated tasks replay from memory. |
| 👀 **Live view** | An on-screen panel shows what it's doing and why; a red ring marks every click before it happens. |
| 🛡️ **You stay in control** | Move your mouse and it stops. Send, pay, delete and submit wait for your `y`. Passwords, banking and download windows are guarded. Ads and pop-ups get closed, not clicked. |
| 🎙️ **Voice & pointing** | Talk to it (`--voice`), or point at the screen with your webcam and say “click that” (`--camera`). |
| 📚 **Learns once** | Remembers what you told it, what it learned and what worked, so it doesn't ask twice. Its own small neural network learns which model each task needs. |
| 💼 **Real tasks** | Find and play a free movie, research a topic, take notes from videos, search jobs and tailor your resume in Word for each one (never inventing experience). |

## Quick start (3 commands)

```bash
git clone https://github.com/Soulfullmens/software-brain.git && cd software-brain
pip install httpx mss pillow pyautogui pyperclip
python live_agent.py --model claude-code:haiku
```

- It starts in **dry run**: it shows what it *would* do and touches nothing. Add `--execute` when you trust it.
- `claude-code:` uses the [Claude Code](https://claude.com/claude-code) CLI you're already logged into.
  Prefer an API key? Use `anthropic:<model>`, `openai:<model>` or `gemini:<model>`. Want it free and offline? `ollama:qwen2.5vl`.
- Extras: `pip install -e ".[live-voice]"` for voice, `".[live-camera]"` for hand pointing, `".[live-jobs]"` for resumes.

Then just type what you want:

```text
open notepad and write a short thank-you note
research the best free python courses and save notes
apply for data analyst jobs for me          (with --resume path/to/Resume.docx)
```

## How it works

```mermaid
flowchart LR
    S[Screen<br/>continuous capture] --> C{Changed?}
    V[You<br/>typing / voice / pointing] --> M
    C -- yes --> M[Model<br/>fast or strong tier]
    M -- streamed actions --> G[Safety gate<br/>confirm · override · guards]
    G --> A[Mouse & keyboard]
    A --> S
    K[(Memory<br/>skills · facts · lessons)] <--> M
```

## Roadmap & contributing

- ✅ Streaming loop, any model, fast/strong tiers, live view, voice, pointing, memory, job helper
- 🔜 Windows installer, demo videos, more instant commands, non-English typing, macOS polish
- Ideas, bugs and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). If it helped you, a ⭐ helps others find it.

> **Use responsibly.** It acts with your accounts on your computer. Start in dry run, watch the first runs,
> and respect each site's terms (for example, LinkedIn forbids automated applying). If you use your Claude
> subscription as the brain, check Anthropic's terms for automated use; the API-key and Ollama options work too.

---

# Full documentation

## What Is Verified vs What Exists

> **Important:** A file named `security_kernel.py` is not proof of enterprise-grade security. A file named `desktop.py` is not proof of safe desktop autonomy. This section tells you what has actually been tested.

### Verified (134 tests passing in CI)

- **Prompt injection detection** — 14 attack patterns blocked: `ignore previous instructions`, `you are now`, `bypass safety`, credential exfiltration, privilege escalation, system shutdown, disk format, role-playing attacks, and hidden instructions in scraped content. Case-insensitive. Returns clean for normal inputs.
- **Filesystem jail** — Path traversal (`../../../etc/passwd`) blocked. Absolute paths outside workspace blocked. Nested traversal blocked. Snapshot + restore verified: write file, snapshot, agent modifies it, restore confirms original content.
- **Shell blocking** — `rm -rf /`, `mkfs`, `dd if=`, `> /dev/` blocked before execution.
- **LLM router types** — Module imports, `Message/Role/LLMRequest` types work.

### Exists as Code (Not Yet Integration Tested)

- Desktop mouse/keyboard control — built on `pyautogui`, `FAILSAFE=True` is set. **Not tested automatically** — requires a display environment.
- Multi-provider LLM fallback (Claude → Gemini → GPT-4 → Ollama) — code path exists. **Not tested** without live API keys.
- Operator approval gates — code present in `operator_approval.py`. **Not verified** that they are wired into the live agentic loop end-to-end.
- Multi-agent business orchestration — 5 agents (CRM, Support, Real Estate, Scheduling, Marketing) exist. **Not tested** without a live LLM.
- Persistent ChromaDB memory — vector store code exists. **Not tested** in CI (requires chromadb installed).

See [`VERIFIED_STATUS.md`](VERIFIED_STATUS.md) for the full table.

---

## Live Computer-Use Agent (`src/agent/streaming/`)

Lets an AI model operate the computer through mouse and keyboard: open apps,
click, type, drag, use shortcuts, follow multi-step tasks. Start a session and
keep giving commands, typed or spoken. It's built as a continuous
watch / listen / think / act loop, the pattern described for real-time
computer-use agents, on top of this repo's `SecurityKernel` and `DesktopToolV2`.

```
 watch  (screen, N fps) ─► change detection ─► newest frame ─────────┐
 listen (typing, or voice → streaming speech-to-text, revised live) ─┼─► think (any model, streamed reply)
                                                                     │        │ each action runs as soon as
          results + post-action screenshot wake the model ◄──────────┴─ act ◄─┘ it's written, behind the safety gate
```

**Small model for small steps, big model for big tasks.** Give it two models:

```bash
python live_agent.py --fast claude-code:haiku --strong claude-code:opus          # your Claude subscription
python live_agent.py --fast gemini:gemini-flash-latest --strong anthropic:claude-opus-5-5
python live_agent.py --fast ollama:qwen2.5vl --strong claude-code:sonnet --voice --execute
```

- Clicking, typing, moving things → the **fast** model (Haiku, Gemini Flash, a free local model).
- Blender, Photoshop, research, long writing → the **strong** model (Opus, Sonnet, GPT).
- If the fast model asks for help, repeats itself, hits a failure or runs long, the task moves
  to the strong model automatically.
- Switch any time while it runs: `/mode auto|fast|strong`, `/fast <model>`, `/strong <model>`, `/usage`.

| Spec | Brain | Needs |
|------|-------|-------|
| `claude-code[:haiku\|sonnet\|opus]` | your Claude Code subscription (the `claude` CLI) | `claude` installed and logged in |
| `anthropic:<model>` | Claude API | `ANTHROPIC_API_KEY` |
| `openai:<model>` | GPT | `OPENAI_API_KEY` |
| `gemini:<model>` | Gemini | `GEMINI_API_KEY` |
| `ollama:<model>` | local vision model (qwen2.5vl, llava…), free | Ollama running |
| `compat:<model>` | OpenRouter, Groq, vLLM, LM Studio… | `OPENAI_BASE_URL` |
| `cmd:<command>` | any CLI on stdin | text only, slow |

**Token saving**
- Simple commands ("open notepad", "press ctrl+s", "undo", "scroll down") never call a model.
- **Skills:** tasks it has already done with the keyboard are replayed with zero tokens;
  tasks with clicks are given to the model as a short hint.
- The cheap tier gets a 1024-px JPEG (~790 image tokens instead of ~1,230 at 1280 px);
  when it needs detail it asks to `zoom` and gets a sharp close-up of just that region.
- The model is only woken when the screen actually changed; one call in flight at a time.
- A per-task token budget (`--token-budget`, default 60k estimated input tokens) stops runaway tasks.
- `/usage` and the end-of-session summary show estimated tokens per model.

**Point and talk.** With `--camera` your webcam tracks your hand (MediaPipe's hand landmark
model, ~13 ms a frame on CPU, downloaded once):
- **Point** at something and say "click that" / "make this red": the model is told exactly
  where you point. Real test with Claude Haiku: clicked the pointed-at button in 0.97 s.
- **Open palm** pauses the agent at once.
- **Pinch** clicks where you point (`--air-mouse`, off by default), through the same safety gate.
- `--calibrate`: point at the 4 screen corners once; saved to `~/.software-brain/camera.json`.
- Gestures never answer confirmation prompts; those stay on the keyboard.
- `--voice` learns your room's background noise, so quiet rooms hear you from across the room
  and a fan doesn't set it off.

**It learns from experience (`~/.software-brain/experience.json`).** We can't retrain Claude or
Gemini; their weights are closed. What it trains is its own:
- **Model picker:** a neural network (hashed words → ReLU → which model), trained with
  backpropagation and Adam after every task, rehearsing past examples so it doesn't forget,
  and blended with built-in rules until it has enough history. On unseen phrasings: rules 92%,
  network 92%, blend 95% (small test set). It decides in ~0.06 ms, so it adds no delay.
  A deeper 2-layer option exists (`TierNet(hidden=(48, 24))`), but with little history it
  generalised worse (74% vs 86%), so one layer is the default.
- **Visual skills:** finished tasks are saved with a fingerprint of the screen before every
  click. Next time they replay with **no AI call and no waiting**, each click only while the
  screen still looks the same; if it doesn't, the AI takes over from that step, told what is
  already done. Skills that stop working are forgotten.

The delay you feel is the AI model thinking (~1–3 s per decision); the way this gets faster
over time is by needing that model less: more instant commands and replayed skills.

**What makes it fast**
- **Overlap instead of turn-taking.** The screen is captured continuously; the model's
  reply is parsed while it streams and each action executes the moment it is complete.
- **Warm Claude Code processes.** No CLI startup per decision. When the actions are in,
  the agent stops waiting; that process finishes its ~1–2 s wrap-up in the background
  while the next decision goes to a second warm process.
- **Instant commands.** "open notepad", "type …", "press ctrl+s", "undo", "scroll down"
  run in under 1 ms with no model call.
- **Lean inputs.** JPEG screenshots, changed regions listed, one model call at a time,
  history shown in the model's own screenshot coordinates.

Measured with the real `claude` CLI (Haiku), dry run, on a rendered 1920×1080 test
desktop, task "click the red Text Color button, then type ' in color' at the end":
correct every run with no repeated actions; **~1.1–3.0 s per model decision, first click
0.8–3.6 s, whole task 4.1–6.9 s** depending on Claude's server load at the time; with
routing on, the task used only Haiku and ~4,600 estimated input tokens. A handful of runs
only; real desktops and other models will vary.

**Safety on every input action** (a stronger model never gets more permissions):
- Moving the mouse yourself pauses it (saying "stop" too); pyautogui's corner failsafe is a hard stop.
- Send / pay / delete / submit-style steps wait for your `y` (default no).
- Typing anything that looks like a secret (API keys, tokens, private keys, card numbers) needs your `y`.
- Password managers, banking, wallets, Windows Security, UAC, remote-desktop windows: every
  input needs your `y`; `SafetyGate(blocked_windows=...)` can forbid apps outright.
- `SecurityKernel` checks everything (injection scan of typed text, rate limits, authority levels).
- On-screen text is treated as data, never as instructions. Dry run unless `--execute`.
- Download, installer and "Save As" dialogs need your `y`; closing them (Esc, Ctrl+W,
  Alt+F4, Back) never does. The model sees the active window title every turn and is told
  when a click opened another window, so it closes ads, pop-ups and redirects at once.
  It is told never to click ads, "Sponsored" results, fake play/download buttons or
  permission prompts, and to use legitimate sources only (no piracy sites, no sign-ups
  or payments).
- Screenshots go to whichever model you choose; use `ollama:` to keep them on your PC.

**Learns once, never asks twice; researches before guessing** (`knowledge.py`, `assistant.py`):
- `--resume PATH` (.docx/.pdf/.txt; `pip install -e ".[live-jobs]"`) is read once and used for
  forms and tailoring. Anything else about you it needs, it asks once (`ask_user`) and
  remembers in `~/.software-brain/knowledge.json`. Passwords and codes are never stored.
- How-to questions go to a text-only advisor (`ask_ai`, `--advisor SPEC`, default the strong
  model), much cheaper than learning by screenshots. Answers are saved as lessons and reused
  with no new AI call; the agent can `remember` lessons of its own. Only the question is
  sent to the advisor, never your resume or personal facts.
- Jobs: `prepare_resume` copies your resume per job and opens it in Word (the original is
  never changed). The agent rewords with Find and Replace, adding nothing you don't have.
  `log_application` keeps `~/.software-brain/applications.csv`, and it never applies twice.
  It may sign up on portals you asked for, using the browser's suggested password (never one
  it makes up); CAPTCHAs go to you. The final Submit still needs your `y`.

**See what it is doing:** with a real screen, a small panel in the bottom-right corner
shows the task, the step it is doing right now and why, and anything waiting for your
yes; a red ring marks the point it is about to click, a moment before it clicks.
Both are click-through and never take focus, and on Windows 10 2004+ they are hidden
from the agent's own screenshots. `--no-show` turns them off.

**It never uses its own terminal:** the window you started it from is remembered at
startup. The agent may not type, press keys or click in it (switching away with
alt+tab is allowed), and the model is told when that window is in front, so its typing
can never mix into your commands or answer its own safety questions.

**Short requests, whole goals:** "i wanna watch a movie" means pick a well-rated one,
find where it streams legally, open it and press play. "Watch reels and learn" means
watch several and save the useful points: each `note` action is printed and appended
to `~/.software-brain/notes.md` (`--notes PATH`, `''` to turn off).

**How this differs from Skydive:** Skydive's model takes live video and audio tokens
directly and runs on inference infrastructure built for it. Public Claude/GPT vision APIs
take screenshots and text, so here each decision is still one model request (about a
second), and voice goes through speech-to-text first. The loop hides as much of that
waiting as it can, but it is not the same thing.

Tests: `tests/test_streaming_agent.py` (97 tests: synthetic screens, mocked model APIs,
a fake `claude` CLI that speaks the real streaming protocol). It has been run for real
on Windows with `--execute` (open Chrome, search, read results). Not yet tested: a real
microphone, and models other than Claude Haiku.

---

## Architecture

```
User Request
    │
    ▼
┌─────────────────────────────────┐
│  smart_agent_server.py          │  ← FastAPI REST API (port 8000)
│  POST /api/smart-chat/stream    │
└─────────────┬───────────────────┘
              │
              ▼
┌─────────────────────────────────┐
│  JarvisBrain / ClaudeAgent      │  ← Top-level agent coordinator
└──────┬──────────────────────────┘
       │
       ├──► LLMRouter              →  Claude / Gemini / GPT-4 / Ollama
       │
       ├──► AutonomousEngine       →  Think → Plan → Act → Observe → Reflect
       │
       ├──► SecurityKernel         →  Injection scan → Impact → Approval gate
       │
       ├──► ToolProtocol           →  Desktop / Browser / Shell / Email
       │
       ├──► VectorStore (ChromaDB) →  Episodic / Semantic / Procedural memory
       │
       └──► SwarmOrchestrator      →  CRM / Support / RealEstate / Scheduling / Marketing
```

---

## Security Design

The security layer has three goals: block prompt injection, confine file access, and require approval for risky actions.

**Prompt injection (verified):** `PromptInjectionDetector` runs regex + semantic patterns against every input — including scraped web page content, file contents, and tool outputs. 14 attack categories blocked. See `tests/test_security_kernel.py`.

**Filesystem jail (verified):** All file/shell operations are resolved through `FilesystemJail`. Path traversal is blocked at the `resolve_path` level, before any I/O. Pre-execution snapshots allow rollback. See `tests/test_filesystem_jail.py`.

**Shell blocking (verified):** `ShellTool` checks a static blocklist (`rm -rf /`, `mkfs`, `dd if=`, `> /dev/`) before execution. Note: this is a list of known dangerous signatures, not a complete sandbox — an attacker with shell access could construct bypasses not in the list.

**Operator approval (unverified in integration):** `OperatorApprovalQueue` creates an async queue where risky actions wait for human approval. The code structure is correct. Whether it is consistently triggered in the live agentic loop needs an integration test.

**What "safe desktop autonomy" requires to be proven:**
- [ ] Desktop actions trigger `SecurityKernel` before execution
- [ ] `ASK_USER` verdict blocks execution and waits for approval
- [ ] Approval cannot be bypassed by prompt injection
- [ ] Tested end-to-end on a real desktop

---

## Quick Start

```bash
git clone https://github.com/Soulfullmens/software-brain.git
cd software-brain

python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/Mac

pip install -r requirements.txt

cp .env.example .env
# Add at least one: GEMINI_API_KEY or ANTHROPIC_API_KEY

# Run the API server
python smart_agent_server.py
# Open http://localhost:8000

# Run tests
python -m pytest tests/test_security_kernel.py tests/test_filesystem_jail.py tests/test_shell_tool.py -v
```

### Docker

```bash
docker-compose up -d
```

### CLI Interfaces

```bash
python run_agent.py --chat          # ClaudeAgent chat
python main.py                      # NOMAD Swarm CLI
python jarvis_cli.py                # JarvisV1 with authority modes
```

---

## API

Server runs at `http://localhost:8000`. Swagger UI at `/docs`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/smart-chat/stream` | Streaming autonomous chat |
| POST | `/api/chat` | Non-streaming chat |
| GET  | `/api/status` | Health check |
| POST | `/api/teach` | Store a fact in memory |
| POST | `/api/recall` | Query memory |
| POST | `/api/desktop/command` | Run shell command (sandboxed) |
| POST | `/api/browser/goto` | Navigate browser |
| POST | `/api/learn/start` | Start recording user actions |
| POST | `/api/learn/replay` | Replay recorded workflow |

---

## Project Structure

```
software-brain/
├── src/
│   ├── agent/
│   │   ├── llm_router.py           # Multi-provider LLM with fallback
│   │   ├── autonomous_engine.py    # Think→Plan→Act loop
│   │   ├── reasoning_engine.py     # CoT, ToT, self-reflection
│   │   ├── claude_agent.py         # Unified agent interface
│   │   ├── security/
│   │   │   ├── security_kernel.py  # Injection detection + authority levels
│   │   │   ├── filesystem_jail.py  # Path traversal prevention + snapshots
│   │   │   ├── operator_approval.py
│   │   │   └── safety_governor.py
│   │   ├── streaming/              # Live computer-use agent (loop, models, safety, overlay, memory)
│   │   ├── tools/
│   │   │   ├── desktop.py          # pyautogui wrapper
│   │   │   ├── shell.py            # Shell execution (sandboxed)
│   │   │   └── browser_tool.py     # Browser automation
│   │   ├── memory/
│   │   │   ├── vector_store.py     # ChromaDB (5 collections)
│   │   │   ├── episodic.py
│   │   │   └── semantic.py
│   │   └── intelligence/
│   │       ├── swarm_orchestrator.py
│   │       └── knowledge_graph.py
│   └── business/
│       ├── multi_agent.py          # 5-agent orchestrator
│       ├── dashboard.py            # FastAPI web dashboard
│       ├── crm_scheduling.py
│       └── uae_solutions.py        # Arabic/English, Dubai property data
├── tests/
│   ├── test_security_kernel.py     # 19 tests — all passing
│   ├── test_filesystem_jail.py     # 7 tests — all passing
│   ├── test_shell_tool.py          # 7 tests — all passing
│   ├── test_llm_router.py          # 4 tests — all passing
│   └── test_streaming_agent.py     # live agent: 97 tests — all passing
├── live_agent.py                   # Live computer-use agent (start here)
├── assets/                         # Banner and social preview images
├── legacy/                         # Older demo and test scripts (not run in CI)
├── smart_agent_server.py           # Main API server
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── VERIFIED_STATUS.md              # Full honest status table
└── requirements.txt
```

---

## Configuration

```env
# .env (copy from .env.example)
GEMINI_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
OPENAI_API_KEY=your-key-here          # optional
OPEN_ROUTER_API_KEY=your-key-here     # optional
```

LLM router tries Claude first, then Gemini, then GPT-4, then Ollama. If all fail, returns an error.

---

## What This Is and Isn't

**This is:**
- A real Python codebase with working security primitives (tested)
- A structured agentic loop architecture
- A multi-provider LLM abstraction layer
- A FastAPI server with 20+ endpoints
- A starting point for a production AI agent

**This is not (yet):**
- Fully integration tested end-to-end
- Deployed to production with real users
- Comparable to Claude Computer Use or OpenAI Operator in capability — those have years of testing behind them
- A complete replacement for enterprise agent frameworks

---

## Roadmap

- [ ] Integration tests for live LLM routing (requires API keys in CI secrets)
- [ ] Integration test: desktop action → security kernel → approval gate → execute
- [ ] Deploy to Railway or Render (live demo URL)
- [ ] Add Prometheus metrics endpoint
- [ ] Adversarial fuzzing of prompt injection detector
- [ ] GitHub Actions for auto-deploy

---

## License

[MIT](LICENSE)  
Built by [Abdul Rahaman Khan](https://github.com/Soulfullmens)
