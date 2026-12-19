#!/usr/bin/env sh
# Software Brain installer for macOS and Linux.
#   curl -fsSL https://raw.githubusercontent.com/Soulfullmens/software-brain/master/install.sh | sh
# Installs into ~/software-brain (or $SB_DIR) with its own virtual environment.
# No sudo, nothing outside that folder. Safe to run again to update.
set -eu

REPO="${SB_REPO:-https://github.com/Soulfullmens/software-brain.git}"
DIR="${SB_DIR:-$HOME/software-brain}"
say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || die "git is not installed (macOS: xcode-select --install; Linux: sudo apt install git)"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || die "Python 3.10 or newer is needed (python.org, or: brew install python)"

if [ -d "$DIR/.git" ]; then
  say "Updating $DIR"
  git -C "$DIR" pull --ff-only
else
  [ -e "$DIR" ] && die "$DIR exists and is not a Software Brain checkout; set SB_DIR to another folder"
  say "Downloading into $DIR"
  git clone --depth 1 "$REPO" "$DIR"
fi

cd "$DIR"
[ -d .venv ] || { say "Creating a virtual environment"; "$PY" -m venv .venv; }
say "Installing the live agent's packages"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet httpx mss pillow pyautogui pyperclip pynput

say "Checking this computer"
.venv/bin/python live_agent.py --doctor || true

cat <<MSG

Installed in $DIR. Next:
  cd "$DIR" && . .venv/bin/activate
  python live_agent.py --demo                       # see it work, no model needed
  python live_agent.py --model claude-code:haiku    # your Claude Code login (dry run)
Add --execute when the plans look right. Voice: pip install -e ".[live-voice]"
MSG
