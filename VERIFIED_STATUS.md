# Verified vs Unverified — Honest Status

This document separates what has been **tested and proven** from what **exists as code** but has not been end-to-end verified.

A file existing is not proof of a feature working. Tests are proof.

---

## Security

| Claim | Status | Proof |
|-------|--------|-------|
| Prompt injection detection (14 attack patterns) | VERIFIED | `tests/test_security_kernel.py` — 14 injection patterns blocked |
| Case-insensitive injection detection | VERIFIED | Test passes |
| Injection detection in scraped web content | VERIFIED | Test passes |
| Clean inputs not falsely blocked | VERIFIED | Test passes |
| 5 authority levels exist (LOCKED/PARANOID/SAFE/BALANCED/EXPERT) | VERIFIED | Test passes |
| BLOCK verdict exists and cannot be bypassed at code level | VERIFIED | Enum value confirmed |
| Filesystem jail blocks `../../../etc/passwd` path traversal | VERIFIED | `tests/test_filesystem_jail.py` — test passes |
| Filesystem jail blocks absolute paths outside workspace | VERIFIED | Test passes |
| Filesystem jail blocks nested traversal `subdir/../../` | VERIFIED | Test passes |
| Snapshot + restore of files before modification | VERIFIED | Test passes — write file, snapshot, modify, restore, verify original |
| Shell blocks `rm -rf /`, `mkfs`, `dd if=`, `> /dev/` | VERIFIED | `tests/test_shell_tool.py` — blocked by static signature list |
| Full SecurityKernel pipeline (all 10 subsystems working together) | UNVERIFIED | Code exists, no end-to-end integration test yet |
| Prompt injection bypass resistance (adversarial inputs) | UNVERIFIED | Only regex patterns tested — no adversarial fuzzing done |
| Security under concurrent agents | UNVERIFIED | No concurrency tests |

---

## Desktop Control

| Claim | Status | Proof |
|-------|--------|-------|
| `pyautogui` installed and imported | UNVERIFIED | Optional dependency — depends on environment |
| `FAILSAFE=True` (move mouse to corner to abort) | CODE EXISTS | Set in `desktop.py:14` — not tested automatically |
| Mouse move to coordinates | UNVERIFIED | Requires display environment (headless CI won't work) |
| Click at coordinates | UNVERIFIED | Requires display environment |
| Keyboard typing | UNVERIFIED | Requires display environment |
| Screenshot capture | UNVERIFIED | Requires display environment |
| Desktop actions require approval before execution | UNVERIFIED | OperatorApproval code exists, integration not tested |

**Honest statement:** Desktop control is built on `pyautogui` with a fail-safe. Whether approval gates are wired into the live agentic loop has not been verified with an integration test.

---

## Live Computer-Use Agent (`src/agent/streaming/`)

| Claim | Status | Proof |
|-------|--------|-------|
| Agent acts on a partial instruction, before the user finishes | VERIFIED | `tests/test_streaming_agent.py::test_acts_before_instruction_is_finished` |
| Screen capture keeps running while an action executes | VERIFIED | `test_perception_continues_while_action_runs` |
| Unchanged frames are not re-sent to the policy | VERIFIED | `test_static_screen_is_not_resent_to_policy`, `TestFrameDiffer` |
| Only one model call in flight; no backlog of stale frames | VERIFIED | `test_only_one_model_call_in_flight` |
| Human moving the mouse pauses the agent and drops queued actions | VERIFIED | `test_human_mouse_movement_pauses_agent` (simulated cursor) |
| Send/pay/delete-style actions wait for confirmation; denied by default | VERIFIED | `test_sensitive_action_declined_by_default`, `test_sensitive_action_runs_after_approval` |
| Desktop input actions pass through `SecurityKernel.check_action` | VERIFIED | `test_kernel_blocks_injected_text`, `test_locked_authority_blocks_input` |
| Claude / GPT / Gemini / Ollama / OpenAI-compatible adapters send the right request with the screenshot | VERIFIED | `TestModelAdapters` (mocked HTTP) |
| Any CLI (e.g. Claude Code `claude -p`) can act as the model | VERIFIED | `test_command_adapter_runs_any_cli` (stand-in script, not the real CLI) |
| Model click coordinates are scaled from the screenshot to the real screen | VERIFIED | `test_model_coordinates_scaled_to_real_screen` |
| Always-on session: commands one after another; a new one replaces the running task | VERIFIED | `test_persistent_session_takes_one_command_after_another`, `test_new_command_replaces_unfinished_task` |
| Claude Code subscription as the brain (`claude-code:`), sees screenshots | VERIFIED (manual) | Real `claude` CLI + Haiku located a button on a rendered 1920x1080 desktop and completed a 2-step task, dry run; automated via fake CLI in `TestClaudeCodeSession` |
| Actions execute while the model is still writing its reply | VERIFIED | `test_first_action_runs_while_model_still_writing`, `test_parser_emits_actions_mid_stream` |
| Claude Code wrap-up time does not block the next decision | VERIFIED | `test_wrap_up_tail_does_not_block_next_decision` |
| Simple commands run with no model call | VERIFIED | `TestInstantCommands` |
| Next decision sees a screenshot taken after the last action | VERIFIED | `test_policy_sees_screen_captured_after_its_action` |
| Voice: partial transcripts while talking, final on silence, "stop" pauses | VERIFIED | `TestVoice` (fake transcriber, synthetic audio) |
| Real microphone + faster-whisper | UNVERIFIED | Needs audio hardware |
| Fast model for simple tasks, strong model for heavy ones; escalation on ask / repeat / failure / step budget | VERIFIED | `TestTieredPolicy`; real run: Haiku-only for a 2-step task |
| Switch models or pin a tier while running | VERIFIED | `test_pinned_mode_and_live_model_swap` |
| Own ReLU network trained by backprop learns which tier a task needs | VERIFIED | `test_relu_net_learns_with_backprop`, `test_router_learns_from_escalated_task` |
| Learned keyboard skills replay with zero model calls | VERIFIED | `test_learns_and_replays_keyboard_skill_with_zero_model_calls` |
| Smaller screenshots for the cheap tier; zoom maps clicks exactly | VERIFIED | `TestTokenSavings` |
| Per-task token budget | VERIFIED | `test_token_budget_stops_task` (estimates, not billed tokens) |
| Typing secrets / acting in sensitive windows needs confirmation; stronger model gets no extra rights | VERIFIED | `TestExtraSecurity` |
| Router picks well on real tasks over time | UNVERIFIED | Needs real usage history |
| Hand tracker + gesture classifier on real photos (point, fist, victory, thumbs up) | VERIFIED (manual) | MediaPipe HandLandmarker on MediaPipe's sample photos: all 4 classified correctly; 12.6 ms/frame CPU |
| Fist is not mistaken for a pinch (air-mouse click) | VERIFIED | `test_classify` + real fist photo |
| Pointing calibration (homography), smoothing, palm = pause, pinch = one click | VERIFIED | `TestGestures` (synthetic landmarks) |
| Point + "click that" with a real model | VERIFIED (manual) | Real Claude Haiku clicked the pointed-at button in 0.97 s (rendered desktop, dry run) |
| Air-mouse clicks pass the safety gate | VERIFIED | `test_air_mouse_click_still_goes_through_safety_gate` |
| Live webcam on a real PC | UNVERIFIED | No camera here |
| Adaptive noise floor: hears quieter distant speech, ignores steady noise | VERIFIED | `TestFarVoice` (synthetic audio) |
| Learned network: Adam, rehearsal, blend beats rules alone on unseen phrasings | VERIFIED | `TestStrongerLearning`; held-out 95% vs 92% (12 test phrases) |
| Click skills replay only on a matching screen, hand over mid-task otherwise | VERIFIED | `TestVisualSkills` |
| API models (anthropic/openai/gemini/ollama) complete real tasks | UNVERIFIED | Request format tested against mocks only; no keys here |
| Real screen capture (`mss`/`pyautogui`) and real input via `DesktopToolV2` | UNVERIFIED | Needs a display; CI is headless |
| A vision model plans good actions from live frames | UNVERIFIED | Needs an API key and a benchmark; only a fake model is tested |
| Sensitive-action detection catches every risky step | UNVERIFIED | Keyword heuristics plus the policy's own `sensitive` flag; not exhaustive |

---

## Shell Execution

| Claim | Status | Proof |
|-------|--------|-------|
| Blocks `rm -rf /` | VERIFIED | Test passes |
| Blocks `mkfs`, `dd if=`, `> /dev/` | VERIFIED | Test passes |
| Commands run inside workspace directory | CODE EXISTS | `cwd=self.jail.workspace_root` — not tested live |
| All dangerous commands are blocked | UNVERIFIED | Static list of 4 signatures — not exhaustive |
| `PATH` injection via env variables blocked | UNVERIFIED | `env=safe_env` copies env but does not sanitize it |

---

## LLM Routing

| Claim | Status | Proof |
|-------|--------|-------|
| LLMRouter imports without error | VERIFIED | `tests/test_llm_router.py` |
| Message/Role/LLMRequest types work | VERIFIED | Test passes |
| Claude (Anthropic) provider | UNVERIFIED | Requires live API key |
| Gemini (Google) provider | UNVERIFIED | Requires live API key |
| GPT-4 (OpenAI) provider | UNVERIFIED | Requires live API key |
| Ollama (local) fallback | UNVERIFIED | Requires Ollama running locally |
| Auto-fallback when one provider fails | UNVERIFIED | Code path exists, not integration tested |

---

## Memory System

| Claim | Status | Proof |
|-------|--------|-------|
| VectorStore class imports | UNVERIFIED | `chromadb` must be installed |
| Episodic memory stores and retrieves | UNVERIFIED | Requires chromadb |
| Memory persists across sessions | UNVERIFIED | Requires chromadb + file I/O test |

---

## Multi-Agent Business Layer

| Claim | Status | Proof |
|-------|--------|-------|
| Orchestrator class exists | CODE EXISTS | `src/business/multi_agent.py` |
| Natural language routing to correct agent | UNVERIFIED | Requires live LLM |
| CRM lead creation | UNVERIFIED | Requires live LLM |
| Real estate property search | UNVERIFIED | Requires live LLM |
| UAE bilingual response | UNVERIFIED | Requires live LLM |

---

## Web Server / API

| Claim | Status | Proof |
|-------|--------|-------|
| FastAPI app imports | UNVERIFIED | Requires fastapi + uvicorn installed |
| `/api/chat` endpoint responds | UNVERIFIED | Requires running server + live test |
| Streaming responses work | UNVERIFIED | Requires running server |
| Docker build succeeds | UNVERIFIED | Not run in CI yet |

---

## Summary

| Category | Verified | Unverified |
|----------|----------|------------|
| Security (injection, jail, shell) | 26 tests passing | Pipeline integration, bypass resistance |
| Desktop control | 0 | All (requires display) |
| LLM routing | 4 (imports/types) | All live calls |
| Memory | 0 | All (requires chromadb) |
| Business agents | 0 | All (requires live LLM) |
| API server | 0 | All (requires running server) |

**Total verified tests: 37 passing**

---

## What "Production Ready" Actually Means

This project is **production-quality code** with a solid architecture — but it is **not yet production deployed**. 

The difference:

| Production Code | Production Deployed |
|----------------|---------------------|
| Structured, maintainable | Running with real users |
| Security layers present | Monitored in real time |
| Error handling | SLA guarantees |
| Tests for core security | Full test coverage |
| Docker support | CI/CD auto-deploy |

This project is in the first column. Moving to the second column requires: adding live integration tests, setting up monitoring, deploying to a server, and hardening against real-world adversarial inputs.
