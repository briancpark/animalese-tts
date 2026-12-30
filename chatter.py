import unicodedata
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from string import ascii_lowercase

import numpy as np
import soundfile as sf
from scipy import signal

_CUT_SECONDS = 0.240
_VOICED_ONSET_SECONDS = 0.050
_MAX_STEPS_PER_CHAR = 2
_PEAK_LIMIT = 0.78

_ALTERNATES = ("uh", "bi", "di", "ge", "ha", "ki", "la", "mi", "ni",
               "ri", "shi", "ti", "wu", "mm", "oh")
_FRONT_VOWEL = {name[0]: name for name in ("bi", "di", "ge", "ki", "mi", "ni", "ri", "ti")}


@lru_cache(maxsize=1)
def _bank():
    path = Path(__file__).with_name("voices") / "syllables.flac"
    audio, rate = sf.read(path, dtype="float32")
    names = (*ascii_lowercase, *_ALTERNATES)
    rows = audio.reshape(len(names), round(rate * _CUT_SECONDS))
    rows = signal.resample_poly(rows, 2, 1, axis=1)
    return dict(zip(names, rows)), rate * 2


def _letter(char):
    base = unicodedata.normalize("NFD", char.lower())[0]
    return base if base in ascii_lowercase else ascii_lowercase[ord(base) % 26]


def _take(letter, following, index):
    if letter == "m" and not following:
        return "mm"
    if letter == "s" and following == "h":
        return "shi"
    if letter == "o" and not following:
        return "oh"
    if letter == "u" and index % 2:
        return "uh"
    if letter in "hl" and following in ("a", "o"):
        return letter + "a"
    if letter == "w" and following in ("o", "u"):
        return "wu"
    if following in ("e", "i", "y") or (not following and index % 2):
        return _FRONT_VOWEL.get(letter, letter)
    return letter


def _pause(char):
    if char in ".!?":
        return 1.8
    if char in ",;:":
        return 1.15
    return 0.56 if char.isspace() else 0.2


def _inflection(word, i, index, punctuation):
    progress = i / (len(word) - 1) if len(word) > 1 else 1.0
    accent = (ord(word[i]) + 3 * i + index) % 7 - 3
    semitones = 0.90 * accent + 2.3 * np.sin(progress * np.pi) - progress
    bend = 0.075 if i % 2 == 0 else -0.08
    if punctuation == "?":
        semitones += 4.1 * progress ** 3
        if progress == 1:
            bend = 0.16
    elif punctuation == "!":
        semitones += 2.4 - 2 * progress
        if progress == 1:
            bend = -0.14
    elif progress == 1:
        semitones -= 1.5 if punctuation == "." else 0.4
        bend = -0.10
    return 2 ** (semitones / 12), bend


def _syllable(samples, length, rate, bend, source_rate):
    t = np.arange(length) / length
    span = length * rate
    onset_offset = max(0, _VOICED_ONSET_SECONDS * source_rate - span * 0.78)
    pos = onset_offset + span * t * (1 + bend * (t - 1))
    clip = np.interp(pos, np.arange(len(samples)), samples, right=0)
    clip *= np.sin(np.minimum(1, t / 0.10) * np.pi / 2) ** 2
    clip *= np.sin(np.minimum(1, (1 - t) / 0.38) * np.pi / 2) ** 2
    return clip


def render(text, sample_rate, step, pitch):
    """Render one clip. The letter clock is independent of the playback pitch."""
    bank, source_rate = _bank()
    playback = np.clip(2.0 * (pitch / 240) ** 0.70, 0.92, 3.8)
    rate = source_rate / sample_rate * playback
    overlap = int(step * 0.39)
    output = np.zeros(_MAX_STEPS_PER_CHAR * step * len(text) + overlap, dtype=np.float32)
    cursor = 0
    index = 0
    for letters, group in groupby(text, key=str.isalpha):
        token = "".join(group)
        start = index
        index += len(token)
        if not letters:
            cursor += sum(int(_pause(c) * step) for c in token)
            continue

        word = "".join(map(_letter, token))
        punctuation = text[index:index + 1]
        for i, letter in enumerate(word):
            following = word[i + 1:i + 2]
            key = _take(letter, following, start + i)
            vowel = letter in "aeiou"
            duration = 1.14 if vowel else 0.99
            if i and word[i - 1] == letter:
                duration *= 0.72
            if not following:
                duration *= 1.45 if punctuation in (".", "!", "?", "") else 1.22
            count = max(1, int(step * duration))
            pitch_factor, bend = _inflection(word, i, start, punctuation)
            length = count + overlap
            clip = _syllable(bank[key], length, rate * pitch_factor, bend, source_rate)
            output[cursor:cursor + length] += clip * (1.04 if vowel else 0.93)
            cursor += count

    sos = signal.butter(3, min(6400, 0.44 * sample_rate), fs=sample_rate, output="sos")
    audio = signal.sosfilt(sos, output[:cursor + overlap])
    return (_PEAK_LIMIT * np.tanh(audio * 2.15)).astype(np.float32)
