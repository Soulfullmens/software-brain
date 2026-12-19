"""Software Brain desktop app. Run: python app.py (needs Tk; see src/agent/streaming/desktop_app.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.streaming.desktop_app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
