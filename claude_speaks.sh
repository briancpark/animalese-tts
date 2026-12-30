#!/bin/bash
# Claude Code Animalese Hook
# This script speaks Claude's responses in Animalese
#
# Usage as a hook: Add to Claude Code settings
# Or run manually: echo "text" | ./claude_speaks.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$SCRIPT_DIR/.venv/bin/python3" ]; then
    export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate animalese-tts 2>/dev/null
fi

if [ "$#" -gt 0 ]; then
    TEXT="$*"
elif [ ! -t 0 ]; then
    TEXT=$(cat)
fi

[ -n "$TEXT" ] || exit 0
if [[ -S /tmp/animalese.sock && -O /tmp/animalese.sock ]]; then
    printf '%s\n' "${TEXT//$'\n'/ }" | nc -w 1 -U /tmp/animalese.sock 2>/dev/null && exit 0
fi
exec "$SCRIPT_DIR/speak.py" --stdin <<< "$TEXT"
