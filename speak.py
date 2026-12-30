#!/usr/bin/env python3
"""
Real-time Animalese TTS CLI tool
Usage:
    echo "Hello!" | python speak.py
    python speak.py "Hello world!"
    python speak.py --stdin < file.txt
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import soundfile as sf

from animalese_clean import CleanAnimalese

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None


def make_synthesizer(voice_type, speed):
    duration = 55 / speed if speed > 0 else 0
    if not 1 <= duration <= sys.maxsize:
        raise ValueError("--speed must produce a duration of at least 1 ms (0 < speed <= 55)")
    return CleanAnimalese(char_duration_ms=int(duration), voice_type=voice_type)


def speak_text(text, voice_type="normal", speed=1.0, use_file=False):
    """Convert text to Animalese and play it immediately."""
    synthesizer = make_synthesizer(voice_type, speed)
    play_audio(synthesizer.synthesize(text), synthesizer.sample_rate, use_file)


def play_audio(audio, sample_rate, use_file=False):
    """Play audio synchronously or raise RuntimeError if no player succeeds."""
    if sd is not None and not use_file:
        try:
            sd.play(audio, samplerate=sample_rate)
            sd.wait()
            return
        except Exception as e:
            print(f"Direct playback failed: {e}, falling back to file playback", file=sys.stderr)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "speech.wav")
        sf.write(path, audio, sample_rate)
        players = [
            ["aplay", path],
            ["paplay", path],
            ["ffplay", "-loglevel", "error", "-nodisp", "-autoexit", path],
        ]
        if shutil.which("powershell.exe"):
            try:
                windows_path = path if os.name == "nt" else subprocess.check_output(
                    ["wslpath", "-w", path], text=True, stderr=subprocess.DEVNULL
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                pass
            else:
                quoted = windows_path.replace("'", "''")
                command = f"(New-Object Media.SoundPlayer '{quoted}').PlaySync()"
                players.insert(0, ["powershell.exe", "-NoProfile", "-Command", command])

        for command in players:
            try:
                result = subprocess.run(
                    command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                )
                if command[0] == "ffplay" and result.stderr:
                    raise RuntimeError(result.stderr.decode(errors="replace").strip())
                return
            except (OSError, subprocess.CalledProcessError):
                continue
    raise RuntimeError("Audio playback failed. Check your output device or install aplay, paplay or ffplay.")


def main():
    parser = argparse.ArgumentParser(description="Speak text as Animalese")
    parser.add_argument('text', nargs='*', help='Text to speak')
    parser.add_argument('--stdin', action='store_true', help='Read from stdin')
    parser.add_argument('--voice', choices=['high', 'normal', 'low'],
                       default='normal', help='Voice type')
    parser.add_argument('--speed', type=float, default=1.0,
                       help='Speech speed (0.5 = slow, 2.0 = fast)')

    args = parser.parse_args()

    if args.text and not args.stdin:
        text = ' '.join(args.text)
    elif args.stdin or not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        parser.error("Provide text or use --stdin")

    if text:
        try:
            speak_text(text, voice_type=args.voice, speed=args.speed)
        except ValueError as e:
            parser.error(str(e))
        except (OSError, RuntimeError) as e:
            parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
