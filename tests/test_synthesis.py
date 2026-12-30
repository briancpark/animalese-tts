import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from animalese_clean import CleanAnimalese
from animalese_v2 import AnimaleseV2
from simple_animalese import SimpleAnimalese


class SynthesisTests(unittest.TestCase):
    def test_distinct_syllables_even_at_fastest_dashboard_speed(self):
        for voice, pitch in (("low", 120), ("normal", 240), ("high", 420)):
            with self.subTest(voice=voice):
                synth = CleanAnimalese(voice_type=voice, base_pitch=pitch, char_duration_ms=27.5)
                clips = [synth.synthesize(c) for c in "abcdefghijklmnopqrstuvwxyz"]
                self.assertEqual(len({clip.tobytes() for clip in clips}), 26)
                for clip in clips:
                    self.assertGreater(np.sqrt(np.mean(clip**2)), 0.035)
                    self.assertLessEqual(np.max(np.abs(clip)) * 1.25, 1)

    def test_punctuation_shapes_spoken_audio_before_the_pause(self):
        synth = CleanAnimalese()
        statement = synth.synthesize("Really.")
        question = synth.synthesize("Really?")
        end = np.flatnonzero(np.abs(statement) > 0.01)[-1]
        self.assertFalse(np.array_equal(statement[:end], question[:end]))
        np.testing.assert_array_equal(question, synth.synthesize("Really?"))

    def test_style_and_non_ascii(self):
        with self.assertRaises(ValueError):
            CleanAnimalese(style="unknown")
        synth = CleanAnimalese(sample_rate=22050)
        np.testing.assert_array_equal(synth.synthesize("café"), synth.synthesize("cafe"))
        self.assertTrue(synth.synthesize("こんにちは").any())
        self.assertFalse(synth.synthesize("123...").any())

    def test_uppercase_dotted_i_produces_one_sound(self):
        for synth in (CleanAnimalese(), AnimaleseV2(), SimpleAnimalese()):
            with self.subTest(synth=type(synth).__name__):
                audio = synth.synthesize("İ")
                self.assertEqual(len(audio), len(synth.synthesize("i")))
                self.assertGreater(np.max(np.abs(audio)), 0)

    def test_rejects_unusable_pitch_and_duration(self):
        for pitch in (0, -1, np.nan, np.inf):
            with self.subTest(pitch=pitch), self.assertRaises(ValueError):
                CleanAnimalese(base_pitch=pitch)
        with self.assertRaises(ValueError):
            CleanAnimalese(char_duration_ms=0)

    def test_greeting_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "hello.wav"
            CleanAnimalese().save("Hello, welcome to my island!", output)
            audio, rate = sf.read(output)
        self.assertEqual(rate, 44100)
        self.assertEqual(audio.ndim, 1)
        self.assertTrue(0 < np.max(np.abs(audio)) < 1)

    def test_voice_presets_and_timing(self):
        low, normal, high = [
            CleanAnimalese(voice_type=voice).synthesize("Hello!")
            for voice in ("low", "normal", "high")
        ]
        self.assertFalse(np.array_equal(low, normal))
        self.assertFalse(np.array_equal(normal, high))
        fast = CleanAnimalese(char_duration_ms=45).synthesize("Hello!")
        self.assertLess(len(fast), len(normal))
