#!/usr/bin/env python3
"""
Animalese TTS Daemon - Real-time streaming speech
Listens on a Unix socket and speaks text as it arrives.

Usage:
    # Start daemon
    python animalese_daemon.py

    # Send text to daemon (in another terminal)
    echo "Hello!" | nc -U /tmp/animalese.sock
    echo "I can speak in real-time!" | nc -U /tmp/animalese.sock
"""

import argparse
from contextlib import suppress
import os
import queue
import signal
import socket
import stat
import sys
import threading

from speak import make_synthesizer, play_audio


def read_message(conn):
    """Read UTF-8 until a trailing newline, EOF, or an idle client."""
    conn.settimeout(1)
    data = bytearray()
    with suppress(TimeoutError):
        while chunk := conn.recv(4096):
            data.extend(chunk)
            if chunk.endswith(b"\n"):
                break
    return data.decode("utf-8")


class AnimaleseDaemon:
    def __init__(self, socket_path="/tmp/animalese.sock", voice_type="normal", speed=1.0):
        self.socket_path = socket_path
        self.voice_type = voice_type
        self.speed = speed
        self.synthesizer = make_synthesizer(voice_type, speed)
        self.audio_queue = queue.Queue()
        self.running = True

    def audio_player_thread(self):
        """Thread that plays audio from the queue."""
        print("Audio player thread started", file=sys.stderr)
        while self.running:
            try:
                audio = self.audio_queue.get(timeout=1)
                if audio is not None:
                    play_audio(audio, self.synthesizer.sample_rate)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Audio playback error: {e}", file=sys.stderr)

    def synthesize_and_queue(self, text):
        """Synthesize text and add to playback queue."""
        if not text.strip():
            return

        try:
            audio = self.synthesizer.synthesize(text)
            self.audio_queue.put(audio)
            print(f"Queued: {text[:50]}...", file=sys.stderr)
        except Exception as e:
            print(f"Synthesis error: {e}", file=sys.stderr)

    def start(self):
        """Start the daemon."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.bind(self.socket_path)
            bound = os.lstat(self.socket_path)
            try:
                sock.listen(5)
                threading.Thread(target=self.audio_player_thread, daemon=True).start()
                print(f"Animalese daemon listening on {self.socket_path}", file=sys.stderr)
                print(f"Voice: {self.voice_type}, Speed: {self.speed}x", file=sys.stderr)

                while self.running:
                    conn, _ = sock.accept()
                    try:
                        with conn:
                            text = read_message(conn)
                        self.synthesize_and_queue(text)
                    except (OSError, UnicodeDecodeError) as e:
                        print(f"Connection error: {e}", file=sys.stderr)
            except KeyboardInterrupt:
                pass
            finally:
                self.running = False
                with suppress(FileNotFoundError):
                    current = os.lstat(self.socket_path)
                    if stat.S_ISSOCK(current.st_mode) and os.path.samestat(bound, current):
                        os.unlink(self.socket_path)
                print("Daemon stopped", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Animalese TTS Daemon")
    parser.add_argument('--socket', default='/tmp/animalese.sock',
                       help='Unix socket path')
    parser.add_argument('--voice', choices=['high', 'normal', 'low'],
                       default='normal', help='Voice type')
    parser.add_argument('--speed', type=float, default=1.0,
                       help='Speech speed')

    args = parser.parse_args()

    try:
        daemon = AnimaleseDaemon(args.socket, args.voice, args.speed)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        daemon.start()
    except ValueError as e:
        parser.error(str(e))
    except OSError as e:
        parser.exit(1, f"Cannot use socket {args.socket}: {e}\n")


if __name__ == "__main__":
    main()
