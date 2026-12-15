# Contributing to Software Brain

Thanks for helping! Bug reports, ideas and pull requests are all welcome.

## Quick setup

```bash
git clone https://github.com/Soulfullmens/software-brain.git && cd software-brain
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,live]"
python -m pytest tests/ -q
```

The live agent's tests (`tests/test_streaming_agent.py`) use synthetic screens and mocked
models, so they need no display, camera, microphone or API key.

## Good first contributions

- **Instant commands:** add common phrases that run with no model call (`src/agent/streaming/instant.py`).
- **App launchers:** add apps to the launch list in `src/agent/tools/desktop_v2.py`.
- **Real-world reports:** run it on your OS in dry run and open an issue with what it planned and what went wrong.
- **Docs and demos:** short GIFs of it doing something useful are very welcome.

## Ground rules

- Safety checks stay on by default. Anything that weakens the safety gate needs a clear reason and tests.
- Never commit API keys or tokens. CI runs a secret scan on every push.
- Keep pull requests small and focused, with a test for each fix where possible.
- Be kind in issues and reviews.

## Reporting a security problem

If you find a way to make the agent act without the user's consent, please don't open a public
issue first. Use GitHub's **Security → Report a vulnerability** on this repository.
