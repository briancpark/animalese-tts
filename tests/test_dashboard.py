import io
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import soundfile as sf

from dashboard import DashboardHandler


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name) / "web"
        root.mkdir()
        (root / "index.html").write_text("Dashboard")
        (root / "assets").mkdir()
        (root / "assets" / "app.js").write_text("play()")
        (root.parent / "private.txt").write_text("private")

        class Handler(DashboardHandler):
            web_root = root

        cls.root = root
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, method, path, body=None, content_type="application/json"):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request(method, path, body, {"Content-Type": content_type})
            response = conn.getresponse()
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    def synthesize(self, **settings):
        body = {"text": "Hello!", "voice": "normal", "pitch": 240, "speed": 1}
        return self.request("POST", "/api/synthesize", json.dumps(body | settings))

    def test_voice_controls_generate_playable_wav(self):
        def render(**settings):
            status, headers, data = self.synthesize(**settings)
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "audio/wav")
            self.assertEqual(int(headers["Content-Length"]), len(data))
            with sf.SoundFile(io.BytesIO(data)) as wav:
                self.assertEqual((wav.channels, wav.samplerate, wav.subtype), (1, 44100, "PCM_16"))
                self.assertTrue(wav.read().any())
            return data

        normal = render()
        self.assertEqual(normal, render(style="natural"))
        self.assertNotEqual(normal, render(style="classic"))
        self.assertNotEqual(render(voice="high"), normal)
        self.assertNotEqual(render(pitch=120), normal)
        self.assertLess(len(render(speed=2)), len(normal))
        self.assertGreater(len(render(speed=0.5, voice="low", pitch=420)), len(normal))

    def test_invalid_settings_return_json(self):
        for field, value in (("text", "123!?"), ("text", "a" * 301), ("text", 7),
                             ("voice", "other"), ("style", "other"), ("style", []),
                             ("pitch", 421), ("speed", 0),
                             ("speed", True), ("pitch", "240"), ("speed", float("nan"))):
            with self.subTest(field=field, value=value):
                status, _, data = self.synthesize(**{field: value})
                self.assertEqual(status, 400)
                self.assertTrue(json.loads(data)["error"])

    def test_rejects_invalid_payloads(self):
        for body, content_type, expected in (
            (b"{", "application/json", 400),
            (b"[]", "application/json", 400),
            (b"{}", "text/plain", 415),
            (b"x" * 65536, "application/json", 413),
        ):
            with self.subTest(status=expected):
                status, _, data = self.request("POST", "/api/synthesize", body, content_type)
                self.assertEqual(status, expected)
                self.assertTrue(json.loads(data)["error"])

    def test_serves_only_dashboard_files(self):
        self.assertEqual(self.request("GET", "/")[2], b"Dashboard")
        status, headers, data = self.request("HEAD", "/")
        self.assertEqual((status, headers["Content-Length"], data), (200, "9", b""))
        self.assertEqual(self.request("GET", "/assets/app.js?v=1")[2], b"play()")
        for path in ("/assets/", "/../private.txt", "/%2e%2e/private.txt"):
            self.assertEqual(self.request("GET", path)[0], 404)

    def test_cannot_follow_symlink_outside_web_root(self):
        try:
            (self.root / "link").symlink_to(self.root.parent / "private.txt")
        except OSError as error:
            self.skipTest(str(error))
        self.assertEqual(self.request("GET", "/link")[0], 404)
