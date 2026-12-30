#!/bin/bash

SCRIPT_DIR="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

if [ -x "$SCRIPT_DIR/.venv/bin/python3" ]; then
    export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate animalese-tts 2>/dev/null
fi

LAST_TEXT=$(python3 -c '
import json
import sys
from collections import deque

def last_response(event):
    if "last_assistant_message" in event:
        return event["last_assistant_message"]
    if not event.get("transcript_path"):
        return
    with open(event["transcript_path"], encoding="utf-8") as transcript:
        lines = deque(transcript, maxlen=50)
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        message = entry.get("message", entry)
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [part.get("text") for part in content
                     if isinstance(part, dict) and part.get("type") == "text"]
            text = "\n".join(t for t in texts if isinstance(t, str))
            if text:
                return text

try:
    event = json.load(sys.stdin)
    if isinstance(event, dict):
        text = last_response(event)
        if isinstance(text, str):
            print(text)
except (OSError, ValueError, TypeError):
    pass
')

if [ -n "$LAST_TEXT" ]; then
    "$SCRIPT_DIR/speak.py" --stdin <<< "$LAST_TEXT" >/dev/null 2>&1 &
fi

exit 0
