"""Serve the Animalese dashboard on loopback and render speech for browser playback."""

import argparse
import io
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import unquote

import soundfile as sf

from animalese_clean import CleanAnimalese


def render_wav(settings):
    if not isinstance(settings, dict):
        raise ValueError("Send a JSON object with text, voice, pitch, and speed.")
    text = settings.get("text")
    voice = settings.get("voice")
    pitch = settings.get("pitch")
    speed = settings.get("speed")
    if not isinstance(text, str) or len(text) > 300 or not any(c.isalpha() for c in text):
        raise ValueError("Enter up to 300 characters with at least one letter.")
    if voice not in ("normal", "high", "low"):
        raise ValueError("Choose a normal, high, or low voice.")
    if type(pitch) not in (int, float) or not 120 <= pitch <= 420:
        raise ValueError("Choose a pitch between 120 and 420 Hz.")
    if type(speed) not in (int, float) or not 0.5 <= speed <= 2:
        raise ValueError("Choose a speed between 0.5 and 2.")

    synth = CleanAnimalese(voice_type=voice, base_pitch=pitch, char_duration_ms=55 / speed,
                           style=settings.get("style", "natural"))
    wav = io.BytesIO()
    sf.write(wav, synth.synthesize(text), synth.sample_rate, format="WAV", subtype="PCM_16")
    return wav.getvalue()


class DashboardHandler(BaseHTTPRequestHandler):
    web_root = Path(__file__).resolve().parent / "web"
    renders = BoundedSemaphore(4)
    timeout = 10

    def log_message(self, format, *args):
        pass

    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        error = message or self.responses[code][0]
        self.reply(code, "application/json", json.dumps({"error": error}).encode())

    def do_GET(self):
        name = unquote(self.path.partition("?")[0]).lstrip("/") or "index.html"
        try:
            path = (self.web_root / name).resolve()
            if not path.is_relative_to(self.web_root) or not path.is_file():
                return self.send_error(404)
            data = path.read_bytes()
        except (OSError, ValueError, RuntimeError):
            return self.send_error(404)
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.reply(200, mime, data)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/api/synthesize":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415, "Send application/json.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_error(400, "Invalid content length.")
        if length <= 0:
            return self.send_error(400, "Missing request body.")
        if length > 8192:
            return self.send_error(413)
        try:
            settings = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            return self.send_error(400, "Invalid JSON.")

        with self.renders:
            try:
                audio = render_wav(settings)
            except ValueError as error:
                return self.send_error(400, str(error))
        self.reply(200, "audio/wav", audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        print(f"Animalese dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
