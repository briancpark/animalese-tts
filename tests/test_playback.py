import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "sounddevice.py").write_text("raise OSError('No PortAudio')\n")

    def run_cli(self, *args, stdin=""):
        env = dict(os.environ, PATH=str(self.path), PYTHONPATH=str(self.path), TMPDIR=str(self.path))
        return subprocess.run(
            [sys.executable, *args], cwd=ROOT, env=env, input=stdin, text=True,
            capture_output=True, timeout=15,
        )

    @unittest.skipUnless(os.name == "posix", "uses a shell player")
    def test_positional_text_works_with_redirected_stdin(self):
        player = self.path / "aplay"
        player.write_text('#!/bin/sh\n/bin/cp "$1" "$TMPDIR/played.wav"\n')
        player.chmod(0o700)
        result = self.run_cli("speak.py", "Hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.path / "played.wav").is_file())
        audio, rate = sf.read(self.path / "played.wav")
        self.assertEqual(rate, 44100)
        self.assertTrue(audio.any())

    def test_missing_players_report_failure(self):
        result = self.run_cli("speak.py", "--stdin", stdin="Hi")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("play", result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(list(self.path.rglob("*.wav")), [])

    @unittest.skipUnless(os.name == "posix", "uses a shell player")
    def test_ffplay_can_report_a_device_error_with_a_zero_exit_code(self):
        player = self.path / "ffplay"
        player.write_text('#!/bin/sh\necho "No more combinations to try, audio open failed" >&2\n')
        player.chmod(0o700)
        result = self.run_cli("speak.py", "Hi")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("audio open failed", result.stderr)

    def test_invalid_speed_is_usage_error(self):
        for args in (("speak.py",), ("animalese_daemon.py", "--socket", str(self.path / "sock"))):
            with self.subTest(script=args[0]):
                result = self.run_cli(*args, "--speed", "0", stdin="Hi")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("speed", result.stderr)


@unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires Unix sockets")
class DaemonTests(unittest.TestCase):
    def test_daemon_preserves_occupied_path(self):
        from animalese_daemon import AnimaleseDaemon

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing"
            path.write_text("do not delete")
            daemon = AnimaleseDaemon(str(path))
            daemon.running = False
            with self.assertRaises(OSError):
                daemon.start()
            self.assertEqual(path.read_text(), "do not delete")

    def test_read_message_spans_utf8_chunks_without_waiting_for_eof(self):
        from animalese_daemon import read_message

        message = "a" * 4095 + "é\n"
        sender, receiver = socket.socketpair()
        with sender, receiver:
            sender.sendall(message.encode())
            self.assertEqual(read_message(receiver), message)
