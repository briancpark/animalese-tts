import math
import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from models import AnimaleseTTS


@unittest.skipUnless(HAS_TORCH, "neural tests require PyTorch")
class InferenceTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.model = AnimaleseTTS(
                encoder_embed_dim=8, encoder_hidden_dim=8, encoder_n_layers=1,
                decoder_hidden_dim=8, decoder_n_layers=1, n_mels=4,
                vocoder_upsample_rates=[2], vocoder_upsample_kernels=[4],
                vocoder_initial_channel=8, vocoder_resblock_kernels=[3],
                vocoder_resblock_dilations=[[1]],
            ).eval()

        adaptor = self.model.variance_adaptor
        for predictor, value in (
            (adaptor.duration_predictor, math.log(3)),
            (adaptor.pitch_predictor, 180.0),
            (adaptor.energy_predictor, 0.25),
        ):
            torch.nn.init.zeros_(predictor.output.weight)
            torch.nn.init.constant_(predictor.output.bias, value)

    def test_scaled_controls_match_explicit_frame_targets(self):
        chars = torch.tensor([[65]])
        for scales, frames, hz, rms in (
            ({}, 2, 180.0, 0.25),
            ({"duration_scale": 2}, 4, 180.0, 0.25),
            ({"pitch_scale": 1.5}, 2, 270.0, 0.25),
            ({"energy_scale": 2}, 2, 180.0, 0.5),
        ):
            with self.subTest(scales=scales), torch.no_grad():
                expected = self.model(
                    chars,
                    duration_target=torch.tensor([[frames]]),
                    pitch_target=torch.full((1, frames), hz),
                    energy_target=torch.full((1, frames), rms),
                )
                result = self.model.infer(chars, **scales)
                self.assertEqual(result["output_lens"].tolist(), [frames])
                torch.testing.assert_close(result["mel_output"], expected["mel_output"])

    def test_zero_duration_predictions_preserve_speech_and_skip_padding(self):
        torch.nn.init.zeros_(self.model.variance_adaptor.duration_predictor.output.bias)
        result = self.model.infer(torch.tensor([[65, 0], [66, 67]]), torch.tensor([1, 2]))
        self.assertEqual(result["output_lens"].tolist(), [1, 2])
        self.assertTrue(torch.isfinite(result["audio"]).all())

    def test_out_of_vocabulary_characters_use_question_mark(self):
        torch.testing.assert_close(self.model.text_to_audio("café"), self.model.text_to_audio("caf?"))

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.text_to_audio("")

    def test_frame_count_overflow_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.infer(torch.tensor([[65]]), duration_scale=1e40)

    def test_invalid_scales_are_rejected_before_synthesis(self):
        for key in ("duration_scale", "pitch_scale", "energy_scale"):
            for value in (0, -1, math.inf, math.nan):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.model.infer(torch.tensor([[65]]), **{key: value})
