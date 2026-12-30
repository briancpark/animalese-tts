# Animalese TTS

Generate Animalese-style speech from text. The default voice strings together short spoken syllables. Spaces, punctuation, digits, and symbols produce pauses.

## Features

- **Browser dashboard** with three illustrated voices, a sound check, and WAV downloads
- **Natural and Classic styles** - Compare sampled syllables with the original synthesized tones
- **Multiple Voice Types** - High (peppy), normal, and low (cranky) voices
- **Adjustable Speed** - Control how fast characters speak
- **Neural TTS Model** - PyTorch-based model for training on custom data (experimental)

## Quick start

### Installation

Run these commands in the project directory with Python 3.12 on Linux, macOS, or WSL.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy soundfile
```

If you use Conda, activate your `animalese-tts` environment and run the same `pip` command. WAV generation needs no audio device or trained model.

### Listen in a browser

```bash
python dashboard.py
```

Open [the local dashboard](http://127.0.0.1:8767/) and select **Play**. The browser plays the voice through your computer's audio output. Press **Test sound** to check the output independently. The volume slider controls playback only. **Save WAV** downloads the unmodified 44.1 kHz audio.

Start with **Natural** and **Normal**. Try **High** for brighter chatter or **Low** for a deeper voice. Switch to **Classic** and press **Play** to compare the same phrase with the earlier synthesizer. Natural shows pitch relative to the default setting (100%). Classic shows the base pitch in Hz.

The browser sends your text and voice settings to the dashboard server as you edit. The server generates the waveform in memory. It accepts up to 300 characters per clip.

To use a different PC on your tailnet, keep the dashboard running and run this command on the host in a second terminal.

```bash
tailscale serve --bg --https=8767 http://127.0.0.1:8767
```

Open the HTTPS address printed by [Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve) on the listening PC. To remove this route, run `tailscale serve --https=8767 off`.

### Generate Animalese Audio

```bash
# Basic usage
python animalese_clean.py --text "Hello, welcome to my island!" --output hello.wav

# Different voice types
python animalese_clean.py --text "Your text" --voice high --output cute.wav    # Peppy villager
python animalese_clean.py --text "Your text" --voice normal --output normal.wav
python animalese_clean.py --text "Your text" --voice low --output grumpy.wav   # Cranky villager

# Adjust speed (lower = faster)
python animalese_clean.py --text "Excited!" --speed 45 --output fast.wav
python animalese_clean.py --text "Slow speech" --speed 70 --output slow.wav

# Adjust base pitch
python animalese_clean.py --text "Higher pitch" --pitch 300 --output high_pitch.wav
```

## Synthesizer Options

| Option | Description | Default |
|--------|-------------|---------|
| `--text` | Text to convert to Animalese | (required) |
| `--output` | Output WAV file path | `animalese_clean.wav` |
| `--voice` | Voice type: `high`, `normal`, `low` | `normal` |
| `--style` | `natural` for voiced syllables or `classic` for harmonic tones | `natural` |
| `--pitch` | Pitch control. Natural uses 240 as its neutral setting. Classic takes Hz. | `240.0` |
| `--speed` | Base duration per character in ms, at least 1. Lower values are faster. | `55` |

## Project Structure

```
animalese-tts/
├── animalese_clean.py      # Main synthesizer (recommended)
├── chatter.py              # Natural voice timing and playback
├── voices/syllables.flac   # Original vocal samples
├── animalese_v2.py         # Alternative synthesizer with more features
├── simple_animalese.py     # Basic synthesizer
├── train.py                # Neural TTS training script
├── inference.py            # Neural TTS inference script
├── configs/
│   ├── default.yaml        # Full training config
│   └── demo.yaml           # Quick demo config
├── models/                 # Neural network components
│   ├── animalese_tts.py    # Main TTS model
│   ├── encoder.py          # Character encoder
│   ├── decoder.py          # Mel decoder
│   ├── vocoder.py          # HiFi-GAN vocoder
│   └── ...
├── data/                   # Dataset utilities
├── scripts/                # Data generation scripts
└── utils/                  # Training utilities
```

## Neural TTS (Experimental)

The FastSpeech2 and HiFi-GAN model needs training data. Install the additional dependencies in your active environment.

```bash
python -m pip install -r requirements.txt
```

To check the pipeline on a CPU, generate four samples and run the five-epoch demo. Use a fresh output directory. The demo writes several large checkpoints and produces a test waveform. Use `animalese_clean.py` for speech you can use immediately.

```bash
python scripts/generate_synthetic_data.py --output-dir data/train/demo --num-samples 4
python train.py --config configs/demo.yaml --data-dir data/train/demo --checkpoint-dir checkpoints/demo --device cpu
python inference.py --checkpoint checkpoints/demo/final.pt --text "Hello!" --output demo.wav --device cpu
```

### Generate Training Data

```bash
python scripts/generate_synthetic_data.py --output-dir data/train --num-samples 1000
```

### Train the Model

```bash
python train.py --config configs/default.yaml --data-dir data/train
```

### Run Inference

```bash
python inference.py --checkpoint checkpoints/final.pt --text "Hello!" --output output.wav
```

Training writes `final.pt` when it finishes. It also writes `best.pt` when you pass `--val-dir` and validation loss improves.

Use positive multipliers for `--duration-scale`, `--pitch-scale`, and `--energy-scale`. Larger duration values slow speech down. The default model maps characters outside ASCII to `?`. If you precomputed training features with the older energy calculation, rerun `scripts/preprocess.py` to get frame RMS values.

## How It Works

### Clean Synthesizer (`animalese_clean.py`)

**Natural** uses 41 original spoken syllables generated with OpenAI Sound. The local sample file contains 26 letter sounds followed by 15 alternate takes, each 240 ms long. No game audio is included. Synthesis runs offline.

`chatter.py` selects a syllable for each letter using its neighbors. It varies pitch within each word, gives questions a rising finish, and overlaps adjacent sounds to soften the joins. Speed controls the spacing of letters independently of pitch. The dashboard, `speak.py` and the daemon use this style by default.

**Classic** uses the original harmonic synthesizer. Pass `--style classic` to `animalese_clean.py` or use `CleanAnimalese(style="classic")` in Python.

### Neural TTS

The neural approach uses:
- **Character Encoder** - Transformer-based encoding of input text
- **Variance Adaptor** - Predicts duration, pitch, and energy
- **Mel Decoder** - Generates mel spectrograms
- **HiFi-GAN Vocoder** - Converts mel spectrograms to audio

## Real-Time Speaking

For direct playback, install `sounddevice` with `python -m pip install sounddevice`. It needs PortAudio and an output device. If direct playback is unavailable, the speaker tries system players such as `aplay`, `paplay`, or `ffplay`. On WSL it can also use PowerShell.

`speak.py --speed` takes a multiplier. A value of `2` speaks twice as fast. The WAV generator's `--speed` takes milliseconds per character.

```bash
# Speak text directly
./speak.py "Hello! I can speak Animalese!"

# Pipe text to speak
echo "This is amazing!" | ./speak.py --stdin

# Read from file and speak
cat story.txt | ./speak.py --stdin

# Different voices
./speak.py "I'm peppy!" --voice high
./speak.py "I'm cranky." --voice low

# Adjust speed
./speak.py "Fast!" --speed 2.0      # 2x faster
./speak.py "Slow..." --speed 0.5    # Half speed
```

### Make Claude Code speak to you

This repository includes a [Claude Code Stop hook](https://code.claude.com/docs/en/hooks#stop) in `.claude/settings.json`. When enabled, it speaks the final response in the background. To pipe text manually, run either command below.

```bash
echo 'Hello from Claude!' | ./speak.py --stdin

# Or integrate into your workflow
claude "tell me a joke" | tee /dev/tty | ./speak.py --stdin
```

### Optional playback daemon

Start `python animalese_daemon.py` and run `./claude_speaks.sh "Hello!"` in another terminal. The wrapper uses `nc` to send text to `/tmp/animalese.sock` and falls back to direct playback. Stop the daemon with Ctrl+C. If the socket path is occupied, choose a different path with `--socket` and send text to that path with `nc -U`.

## Tests

Run `python -m unittest discover -s tests -v` from the project directory. The playback tests use temporary files and need no speakers. Neural tests skip when their dependencies are missing.

## Examples

```bash
# Villager greeting
python animalese_clean.py --text "Hello! How are you today?" --voice high --output greeting.wav

# Tom Nook style
python animalese_clean.py --text "Yes, yes! That will be fifty thousand bells." --voice normal --pitch 200 --output nook.wav

# Excited discovery
python animalese_clean.py --text "Oh wow! I found a rare fossil!" --voice high --speed 45 --output excited.wav

# Long dialogue
python animalese_clean.py --text "Let me tell you about my day..." --voice low --speed 60 --output story.wav

# Real-time speaking
./speak.py "I can speak in real-time now!"
```

## License

This project is for educational and research purposes.

## Acknowledgments

- Animalese is a trademark of Nintendo
- Neural architecture inspired by FastSpeech2 and HiFi-GAN
