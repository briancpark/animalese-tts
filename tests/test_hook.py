import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "posix", "The Stop hook runs in Bash")
class StopHookTests(unittest.TestCase):
    def test_speaks_only_the_final_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            speaker = root / "speak.py"
            speaker.write_text('#!/bin/sh\ncat > "$HOME/spoken"\n')
            speaker.chmod(0o755)
            transcript = root / "transcript.jsonl"
            transcript.write_text(
                '{"role":"assistant","content":"old"}\n'
                '{"message":{"role":"assistant","content":[{"type":"text","text":"latest"}]}}\n'
            )
            for extra, expected in [({}, "latest"), ({"last_assistant_message": "direct"}, "direct")]:
                with self.subTest(expected=expected):
                    subprocess.run(
                        ["bash", "-c", 'trap "wait" EXIT; source .claude/hooks/speak_response.sh'],
                        input=json.dumps({"transcript_path": str(transcript), **extra}),
                        env=dict(os.environ, HOME=directory, CLAUDE_PROJECT_DIR=directory),
                        capture_output=True, text=True, check=True, timeout=5,
                    )
                    self.assertEqual((root / "spoken").read_text().strip(), expected)
