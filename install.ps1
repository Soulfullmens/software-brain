# Software Brain installer for Windows (PowerShell).
#   irm https://raw.githubusercontent.com/Soulfullmens/software-brain/master/install.ps1 | iex
# Installs into %USERPROFILE%\software-brain (or $env:SB_DIR) with its own virtual
# environment. No admin rights, nothing outside that folder. Safe to run again to update.
$ErrorActionPreference = 'Stop'

$Repo = 'https://github.com/Soulfullmens/software-brain.git'
$Dir = if ($env:SB_DIR) { $env:SB_DIR } else { Join-Path $HOME 'software-brain' }
function Say($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Die($m) { Write-Host "error: $m" -ForegroundColor Red; throw $m }

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Die 'Git is not installed. Get it from https://git-scm.com/download/win (or: winget install Git.Git), then reopen PowerShell.'
}

# Find Python 3.10+: the py launcher first, then python on PATH.
$Py = $null
foreach ($c in @(@('py', '-3'), @('python'))) {
    if (Get-Command $c[0] -ErrorAction SilentlyContinue) {
        $args2 = @($c | Select-Object -Skip 1) + @('-c', 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)')
        & $c[0] @args2 2>$null
        if ($LASTEXITCODE -eq 0) { $Py = $c; break }
    }
}
if (-not $Py) {
    Die 'Python 3.10 or newer is needed. Get it from https://python.org (tick "Add Python to PATH") or: winget install Python.Python.3.12'
}

if (Test-Path (Join-Path $Dir '.git')) {
    Say "Updating $Dir"
    git -C $Dir pull --ff-only
} else {
    if (Test-Path $Dir) { Die "$Dir exists and is not a Software Brain checkout; set `$env:SB_DIR to another folder" }
    Say "Downloading into $Dir"
    git clone --depth 1 $Repo $Dir
}

Set-Location $Dir
$VenvPy = Join-Path $Dir '.venv\Scripts\python.exe'
if (-not (Test-Path $VenvPy)) {
    Say 'Creating a virtual environment'
    $venvArgs = @($Py | Select-Object -Skip 1) + @('-m', 'venv', '.venv')
    & $Py[0] @venvArgs
}
Say "Installing the live agent's packages"
& $VenvPy -m pip install --quiet --upgrade pip
& $VenvPy -m pip install --quiet httpx mss pillow pyautogui pyperclip pynput uiautomation

Say 'Checking this computer'
& $VenvPy live_agent.py --doctor

Write-Host ''
Write-Host "Installed in $Dir. Next:" -ForegroundColor Green
Write-Host "  cd `"$Dir`"; .\.venv\Scripts\Activate.ps1"
Write-Host '  python live_agent.py --demo                       # see it work, no model needed'
Write-Host '  python live_agent.py --model claude-code:haiku    # your Claude Code login (dry run)'
Write-Host 'Add --execute when the plans look right. Voice: pip install -e ".[live-voice]"'
