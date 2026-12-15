# Legacy scripts

Older experiments, demos and manual test scripts from earlier versions of
Software Brain. They are kept for reference and are not part of the test
suite (that lives in `tests/`). Run them from the repository root, e.g.:

```bash
python legacy/demo_smart_agent.py
```

Many need API keys in `.env` and optional dependencies.

## Older projects

- `phase_p_mvp/`: an earlier research prototype for structural code analysis and calibration.
- `chat_platform/` and `start_chat.py`: an earlier chat web app (`python legacy/start_chat.py`).
- `jarvis-vscode/`: a VS Code extension that talks to the `jarvis_v2` backend at the repo root.

Their paths were updated for the move, but they are not maintained or tested in CI.
