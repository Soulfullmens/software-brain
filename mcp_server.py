"""Software Brain MCP server: let Claude Code, Cursor or Claude Desktop use your computer.

    python mcp_server.py                       # dry run: actions are planned, not performed
    python mcp_server.py --execute             # really click and type
    python mcp_server.py --model claude-code:haiku   # also offer run_task

Add it to Claude Code:  claude mcp add software-brain -- python /full/path/to/mcp_server.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.streaming.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
