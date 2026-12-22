<p align="center">
  <img src="assets/banner.jpg" alt="Software Brain: an open-source AI agent that sees your screen and uses your computer for you" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Soulfullmens/software-brain/actions/workflows/tests.yml"><img src="https://github.com/Soulfullmens/software-brain/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Windows-supported-0078D4?logo=windows" alt="Windows">
  <img src="https://img.shields.io/badge/macOS-supported-black?logo=apple" alt="macOS">
  <img src="https://img.shields.io/badge/Linux-supported-555555?logo=linux&logoColor=white" alt="Linux">
  <img src="https://img.shields.io/badge/MCP-server-7b5cff" alt="MCP server">
  <a href="https://github.com/Soulfullmens/software-brain/stargazers"><img src="https://img.shields.io/github/stars/Soulfullmens/software-brain?style=social" alt="GitHub stars"></a>
</p>

<h3 align="center">Say it. It does it.</h3>

<p align="center">
  An open-source AI agent that watches your screen and uses your mouse and keyboard for you.<br>
  Type it or say it: it opens apps, clicks, types, researches and finishes the job while you watch.<br>
  Works with <b>Claude</b> (including your Claude Code subscription), <b>GPT</b>, <b>Gemini</b>, or <b>free on your own PC with Ollama</b>.
</p>

<!-- DEMO: replace this comment with a 30–60 s screen recording, e.g.
<p align="center"><img src="assets/demo.gif" alt="Software Brain finding and playing a free movie" width="100%"></p>
-->

Most computer-use agents take turns: screenshot, wait for the model, click, screenshot again.
Software Brain **watches, listens, thinks and acts at the same time**. It starts while you are still
talking, runs each action the moment the model writes it, skips the model entirely for simple
commands, and never sends a screenshot when nothing on screen changed.

## Install

**Desktop app** (no terminal needed): download it for Windows, macOS or Linux from
[Releases](https://github.com/Soulfullmens/software-brain/releases), unzip and open **SoftwareBrain**.
The builds aren't code-signed yet: on Windows click *More info → Run anyway*; on macOS right-click the app
and choose *Open*. From source, run `python app.py`.

<p align="center"><img src="assets/desktop-app.png" alt="The Software Brain desktop app: model pickers, switches for real clicks, Background mode, voice, spoken replies, Guide and hand pointing, a live log of every step, and a box to type what you want done." width="88%"></p>

**Terminal, Windows** (PowerShell):

```powershell
irm https://raw.githubusercontent.com/Soulfullmens/software-brain/master/install.ps1 | iex
```

**macOS and Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/Soulfullmens/software-brain/master/install.sh | sh
```

Both installers put everything in a `software-brain` folder in your home directory, with its own
Python environment. They need no admin rights, write nothing outside that folder, and are safe to
run again to update. You need [Git](https://git-scm.com) and [Python 3.10+](https://python.org).

**From source:**

```bash
git clone https://github.com/Soulfullmens/software-brain.git && cd software-brain
pip install httpx mss pillow pyautogui pyperclip pynput
python live_agent.py --doctor
```

### Install with an AI agent

You can ask Claude Code, Cursor or another coding agent to install it: *"Install
github.com/Soulfullmens/software-brain and run `python live_agent.py --doctor`."* The agent can
download and set it up. Only you can grant screen and accessibility permissions (macOS), and only
you should add `--execute`.

## First run

```bash
python live_agent.py --doctor                    # what's missing on this computer, and the exact fix
python live_agent.py --demo                      # see it work: no model, no key, nothing leaves your PC
python live_agent.py --model claude-code:haiku   # dry run with your Claude Code login
```

It starts in **dry run**: it shows what it *would* click and type, and touches nothing. When the plans
look right, add `--execute`. Then just type what you want:

```text
> i wanna watch a top rated horror movie, find one that's free and play it
  plan: launch {"name": "chrome"}             # nothing open yet
  plan: type  "highest rated horror movies free to stream"
  plan: key   ctrl+w                          # a pop-up ad opened, closed it
  plan: click (264, 176)                      # press play on Tubi
  ✓ done: playing a top-rated horror movie on Tubi (free, legal)
```

*(An illustrative session. Real runs print every step the same way.)*

## How it works

<p align="center">
  <img src="assets/how-it-works.jpg" alt="How Software Brain works: your screen and your voice feed any model; each action it writes passes a safety gate and runs on the mouse and keyboard; a fresh screenshot goes back after every action. Moving the mouse or pressing Esc twice stops it." width="100%">
</p>

```mermaid
flowchart LR
    S[Your screen<br/>change-gated] --> M
    V[You<br/>typing, voice, pointing] --> M
    I[Instant commands<br/>no model] --> G
    M[Model<br/>fast or strong tier] -->|each action as it is written| G
    G[Safety gate<br/>kernel, windows, confirmation] --> E[Mouse and keyboard]
    E -->|fresh screenshot| S
    K[(Memory<br/>skills, facts, lessons)] <--> M
    U[You: move the mouse,<br/>or Esc twice] -.->|stop| E
```

## Features

- **Any model, one flag.** `claude-code:haiku` uses the Claude Code CLI you're already logged into.
  `anthropic:`, `openai:`, `gemini:`, `ollama:` (free and local), `compat:` (OpenRouter, Groq, LM Studio,
  vLLM) and `cmd:` work too. No vendor SDKs: every adapter is a thin HTTP client.
- **Cheap model for clicks, strong model for big tasks.** `--fast claude-code:haiku --strong claude-code:opus`.
  It hands a task to the strong model when the cheap one struggles, and a small neural network it trains
  itself learns which tasks need which.
- **Actions run as they stream.** The model's reply is parsed while it's being written, and each action
  runs the moment it's complete.
- **Instant commands, no model.** "open notepad", "press ctrl+s", "scroll down", "type hello", "undo" run in
  about a millisecond with no model call and no key, through the same safety gate.
- **Learns once.** Tasks it has done before replay from memory, with each click checked against what the
  screen looked like last time. Facts you tell it (your phone number, your resume) are remembered, so it
  doesn't ask twice.
- **Live view.** An on-screen panel shows what it's doing and why, and a ring marks every click a moment
  before it happens.
- **Talk to it, three ways.** `--voice` turns speech into text on your own computer (faster-whisper) and
  starts acting on half-finished sentences. Hold **Ctrl+Space** to talk (default), say **"hey brain, …"**
  (`--listen wake`), or just talk (`--listen always`): a filter, with a quick check by the fast model when
  it's unsure, ignores room chatter and the TV. "Stop" always works.
- **It talks back.** `--speak` says answers out loud with your computer's own voice: offline, free, no key.
  Start talking and it goes quiet; it never hears itself as a command.
- **Speak any language.** `--voice-language hi` (or `auto`): say it in Hindi, Spanish, Arabic…, and it is
  understood as an English request.
- **Live mode.** `--live gemini-live:gemini-live-1` connects a realtime voice model that hears you, watches
  the screen as video and acts while you talk. Talk over it and it stops. Every action still passes the
  same safety gate and confirmations. OpenAI Realtime works too (`--live openai-realtime:gpt-realtime`).
- **Reads the app, not just the pixels.** On Windows it reads the front app's buttons, fields and links
  through UI Automation and can press "Save" by name (`click_element`) instead of guessing coordinates.
  When a name isn't found, it falls back to the screenshot.
- **Background mode.** `--background` presses buttons and fills fields through the app itself, so your
  mouse stays where it is and you can keep working (Windows).
- **Private mode.** `--private Notepad` captures only that app's window. Anything else on your screen is
  never seen; when another window is in front, the frame is blank.
- **Full-duplex voice.** `--live gemini-live:gemini-live-duplex-1` listens while it talks, so you can
  interrupt it mid-sentence (use headphones).
- **On-device speech models.** `--speech-models` lists them, `--install-speech-model small` downloads
  one: from 75 MB (fast, English) to 3 GB (most accurate, 99 languages). Your voice never leaves the computer.
- **Measured, not claimed.** [BENCHMARKS.md](BENCHMARKS.md) is rendered from raw runs committed in
  `benchmarks/runs/`; run `python benchmarks/bench_speed.py` on your own machine.
- **Guide mode.** `--guide` points at things on screen and explains each step, and never clicks. Good for
  learning an app, or for checking what it would do.
- **Point and say.** `--camera` tracks your hand: point at something and say "click that".
- **Use it from other agents.** An [MCP server](#use-it-from-other-agents-mcp) lets Claude Code, Cursor or
  Claude Desktop see your screen and act through the same safety gate.
- **Gets real tasks done.** It finds and plays free movies from legal sources, researches and saves notes,
  watches videos and writes down what it learned, and searches jobs and tailors your resume in Word for each
  one (never inventing experience).
- **Checks itself.** `--doctor` tells you what's missing in plain words, with the exact command to fix it.

## Command line

| Flag | What it does |
|---|---|
| `--model SPEC` | one model for everything, e.g. `claude-code:haiku`, `ollama:qwen2.5vl` |
| `--fast SPEC --strong SPEC` | a cheap model for simple steps and a strong one for hard tasks |
| `--execute` | really click and type (without it: dry run) |
| `--once "task"` | run one task and exit |
| `--voice` | talk to it (local speech-to-text) |
| `--listen push\|wake\|always` | hold Ctrl+Space (default), say "hey brain", or just talk |
| `--ptt-key COMBO` | change the push-to-talk keys, e.g. `ctrl+alt` or `f8` |
| `--voice-language CODE` | speak in another language (`hi`, `es`, `auto`…) |
| `--speak` | say answers out loud |
| `--live SPEC` | realtime voice + screen model (`gemini-live:…`, `openai-realtime:…`) |
| `--duplex` | Live mode with headphones: talk over the model |
| `--guide` | point and explain on screen, never click |
| `--background` | press buttons and type without moving your mouse (Windows) |
| `--private APP` | capture only the window whose title contains APP |
| `--no-a11y` | don't read the app's buttons and fields (screenshots only) |
| `--login chatgpt` | sign in once to use your ChatGPT plan (`chatgpt:`) |
| `--speech-models` | list on-device speech models (`--install-speech-model NAME`, `--remove-speech-model NAME`) |
| `--camera` | point at the screen with your webcam |
| `--resume FILE` | your resume (.docx, .pdf, .txt), read once and remembered |
| `--demo` | scripted dry run with no model |
| `--doctor [--ping]` | check this computer's setup (`--ping` also tests your Claude login) |
| `--no-show` | hide the on-screen live panel |
| `--token-budget N` | stop a task that would use more than N input tokens (default 60,000) |

While it runs, type a new task at any time, or `/pause`, `/resume`, `/stop`, `/usage`, `/mode auto|fast|strong`,
`/fast <spec>`, `/strong <spec>`. Answer `y` or `n` when it asks before a sensitive step.

## Use it from other agents (MCP)

`mcp_server.py` is a [Model Context Protocol](https://modelcontextprotocol.io) server, so any MCP client
can see your screen and use your computer through Software Brain's safety gate.

| Tool | What it does |
|---|---|
| `see_screen` | a screenshot and the focused window's title |
| `do_actions` | click, type, key, scroll, drag, launch… in order, each through the safety gate |
| `run_task` | hand a whole task to Software Brain's own agent (when started with `--model`) |

**Claude Code:**

```bash
claude mcp add software-brain -- python /full/path/to/software-brain/mcp_server.py
```

**Claude Desktop, Cursor and others** (in the client's MCP config file):

```json
{
  "mcpServers": {
    "software-brain": {
      "command": "python",
      "args": ["/full/path/to/software-brain/mcp_server.py"]
    }
  }
}
```

It runs as a **dry run** until you add `"--execute"` to `args`. Add `"--model", "claude-code:haiku"` to
enable `run_task`. Sensitive steps (send, pay, delete, submit, passwords) are **never** done through
MCP: there's no person at that end to say yes, and an agent must not approve its own actions, so those
steps come back as "needs the user".

## Use any model

| Spec | Brain | Needs | Sees the screen |
|---|---|---|---|
| `claude-code[:haiku\|sonnet\|opus]` | your Claude Code subscription | `claude` installed and logged in | yes |
| `chatgpt:` or `chatgpt:<model>` | your ChatGPT plan, no API key | the [Codex CLI](https://github.com/openai/codex), then `--login chatgpt` (one click in the app) | yes |
| `anthropic:<model>` | Claude API | `ANTHROPIC_API_KEY` | yes |
| `openai:<model>` | OpenAI API | `OPENAI_API_KEY` | yes |
| `gemini:<model>` | Gemini API | `GEMINI_API_KEY` | yes |
| `ollama:<model>` | a local model, free and offline | [Ollama](https://ollama.com) + a vision model (`ollama pull qwen2.5vl`) | yes |
| `compat:<model>` | OpenRouter, Groq, vLLM, LM Studio… | `OPENAI_BASE_URL` | if the model can |
| `cmd:<command>` | any command line tool | – | text only |

Add `@low`, `@medium`, `@high`, `@xhigh` or `@max` to a `claude-code` spec to set how hard it thinks
(`claude-code:opus@max`). The fast model runs at low effort for speed; the strong model runs at high
unless you pass `--strong-effort`.

### Think first, then act

For anything that needs judgement ("i wanna watch a movie", "apply to five jobs"), the strong model looks
at the screen and writes a plan: what you really want, what "done" looks like, the steps, and the traps
(ads, sign-in walls, paywalls, steps that need your yes). The fast model starts acting right away and
follows the plan as soon as it arrives, so you get Opus-level thinking at Haiku-level speed and cost.

Plans that finish the task are saved as playbooks in `~/.software-brain/playbooks.json`. The next similar
request ("watch a horror movie" after "watch an adventure movie") reuses the playbook with no strong-model
call, so the agent gets better at your kinds of tasks over time. Plans that fail are dropped. Turn it off
with `--think off`.

## Why it feels fast

- **Overlap, not turns.** The screen is captured all the time, the model's reply is read while it streams,
  and each action runs the moment it's complete.
- **Fewer model calls.** Instant commands and remembered tasks need no model at all, and the model is only
  woken when the screen actually changed.
- **Smaller inputs.** The cheap model gets a 1024-px JPEG and asks to `zoom` when it needs detail.
- **Warm processes.** With Claude Code, no process starts per decision: the next decision goes to a second
  process that's already running.

Where the time goes: on a typical step the model's thinking is about 1–3 seconds, and everything else is
milliseconds. That's why it gets faster the more it remembers.

## Compared with a classic screenshot loop

| | Classic screenshot loop | Software Brain |
|---|---|---|
| When it starts | after you finish the request | while you're still typing or talking |
| Screen | a new screenshot every step | continuous; the model is only called on changes |
| Actions | after the whole reply arrives | each one as soon as it's written |
| Simple commands | a model call each | instant, no model |
| Finding a button | guesses pixels | by name from the app's structure, pixels as a fallback |
| Your mouse | taken over | Background mode leaves it free |
| Privacy | the whole screen | Private mode: one app only |
| Voice | type, or one vendor's voice | local speech-to-text, push-to-talk, wake word, any language, or a realtime Live model |
| Repeated tasks | from scratch every time | replayed from memory |
| Models | usually one vendor | any, including free local models |
| You see | logs | a live panel and a ring before every click |

## What leaves your computer

- **To the model you choose:** screenshots (JPEG), your request, and a short history of the last actions.
  With `ollama:` nothing leaves your computer at all.
- **Voice:** turned into text on your computer. Only the text goes to the model. Spoken replies are made
  on your computer too.
- **App structure** (Windows): button and field names of the app in front go to the model as a short
  list, alongside the screenshot.
- **Private mode** (`--private APP`): only that app's window is captured and sent.
- **Live mode** (`--live`, off unless you ask): your voice and screen stream to that provider while it's on.
- **Camera:** processed on your computer. Only the point you're aiming at is sent.
- **Memory** (skills, facts, notes, job applications) stays in `~/.software-brain` on your computer.
- **Research questions** (`ask_ai`) send only the question, never your resume or screen.
- **Passwords** are never stored. No telemetry, no analytics, no account.

## Safety

- **Dry run by default.** Nothing is touched until you add `--execute`.
- **You're always in control.** Move the mouse and it pauses at once. Press **Esc twice** to stop. Slam the
  mouse into a corner for a hard stop.
- **It asks first** before anything that looks like send, pay, delete, submit, or typing a password, key or
  card number. No answer means no.
- **Guarded windows.** In password managers, banking, crypto wallets and Windows security screens, every
  action needs your yes. In download and installer windows, closing them is the only thing it does without asking.
- **It can't talk to itself.** It's blocked from typing into the terminal it was started from.
- **Prompt-injection checks** on everything it types, through the repo's `SecurityKernel`.
- **Honest by design.** It never invents resume experience, uses only legal sources for movies and shows,
  doesn't sign up for paid services, and hands CAPTCHAs to you.

## FAQ

**Is it free?** The software is free and MIT licensed. Models cost whatever their provider charges;
`ollama:` models are free and run on your own computer.

**Does it work on Windows?** Yes. It was built and first run on Windows 11. macOS and Linux work too; on
macOS, allow your terminal under Screen Recording and Accessibility.

**Is it as fast as agents built on a model trained for live video?** In normal mode each decision is one
model call of about 1–3 seconds, made less often. Live mode (`--live`) uses a realtime model that takes your
voice and screen as streams, which is the same idea; how fast it feels depends on that provider.

**Will it do things I didn't ask for?** It acts only on your requests, asks before sensitive steps, and
stops the moment you touch the mouse. Start with dry run and watch the first runs.

**Can I use my ChatGPT or Claude subscription instead of an API key?** Yes. `claude-code:` uses your
Claude Code plan and `chatgpt:` your ChatGPT plan (through the Codex CLI, locked down to answering only:
no shell, apps, browser or plugins). Both count against your plan's limits. Check your provider's terms for
automated use. Live mode is the one feature that always needs a key (Gemini or OpenAI).

**Can it think like Opus without paying for Opus every step?** That's what Think first does: Opus plans,
a small model clicks, and good plans are reused for free. Nobody outside Anthropic can change or copy
Opus's weights, so the agent gets Opus's thinking by calling Opus, not by imitating it. The only weights
it trains are its own small router network.

## Roadmap

- [x] Streaming loop, any model, fast/strong tiers, instant commands, memory
- [x] Live panel, voice, hand pointing, Esc-twice stop
- [x] MCP server, `--doctor`, one-line installers
- [x] Push-to-talk, wake word, chatter filter, spoken replies, any spoken language
- [x] Live mode (realtime voice + screen model) and Guide mode
- [x] Desktop app for Windows, macOS and Linux; sign in with ChatGPT or Claude in one click
- [x] App-structure targeting, Background mode and Private mode (Windows first)
- [x] Full-duplex Live voice, downloadable on-device speech models, published benchmarks
- [ ] Demo videos and code-signed releases
- [ ] App-structure targeting and Background mode on macOS and Linux
- [ ] Public latency benchmarks

## More in this repository

Software Brain started as a wider agent platform: an API server, multi-agent business tools, memory and
the security layer the live agent uses. See [docs/PLATFORM.md](docs/PLATFORM.md) and
[VERIFIED_STATUS.md](VERIFIED_STATUS.md) for what's tested.

## Contributing

Ideas, bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). If it helped
you, a ⭐ helps other people find it.

> **Use responsibly.** It acts with your accounts on your computer. Respect each site's terms (for example,
> LinkedIn forbids automated applying).

## License

[MIT](LICENSE) · Built by [Abdul Rahaman Khan](https://github.com/Soulfullmens)
