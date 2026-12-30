import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HAS_TRAINING = all(find_spec(name) for name in ("torch", "librosa", "tensorboard"))
if HAS_TRAINING:
    import torch

    from data.audio import AudioProcessor
    from data.dataset import create_dataloader
    from utils.losses import MultiResolutionSTFTLoss


@unittest.skipUnless(HAS_TRAINING, "requires the neural training dependencies")
class TrainingTests(unittest.TestCase):
    def test_energy_is_frame_rms(self):
        processor = AudioProcessor()
        audio = np.full(4096, 0.25, dtype=np.float32)
        energy = processor.get_energy(audio)
        self.assertEqual(len(energy), processor.get_mel_spectrogram(audio).shape[1])
        np.testing.assert_allclose(energy[2:-2], 0.25)

    def test_small_dataset_produces_a_partial_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.json").write_text(json.dumps([{"id": "one", "text": "A"}]))
            for key, data in (("mel", np.ones((80, 2))), ("duration", [2]),
                              ("pitch", [200, 200]), ("energy", [0.25, 0.25])):
                (root / key).mkdir()
                np.save(root / key / "one.npy", data)
            batches = list(create_dataloader(
                directory, AudioProcessor(), batch_size=4, num_workers=0, precomputed=True
            ))
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0]["chars"].tolist(), [[65]])

    def test_short_waveform_can_train_the_vocoder(self):
        target = torch.ones(1, 1, 512)
        prediction = torch.full_like(target, 0.5, requires_grad=True)
        loss = sum(MultiResolutionSTFTLoss()(prediction, target))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(loss.item(), 0)

    def test_vocoder_learns_during_warmup_and_adversarial_training(self):
        from unittest.mock import patch

        from train import Trainer
        from utils import load_config

        class SmallDiscriminator(torch.nn.Conv1d):
            def __init__(self):
                super().__init__(1, 1, 3)

            def forward(self, audio):
                features = super().forward(audio)
                return [features], [[features]]

        config = load_config("configs/demo.yaml")
        config["model"]["encoder"].update(hidden_dim=16, n_layers=1, embed_dim=8)
        config["model"]["decoder"].update(hidden_dim=16, n_layers=1)
        config["model"]["vocoder"].update(
            initial_channel=32, resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1]]
        )
        batch = {
            "chars": torch.tensor([[65]]), "char_lens": torch.tensor([1]),
            "durations": torch.tensor([[8]]), "mel_lens": torch.tensor([8]),
            "mels": torch.ones(1, 80, 8), "pitches": torch.full((1, 8), 200.0),
            "energies": torch.full((1, 8), 0.25),
            "audios": torch.sin(torch.arange(2048) * 0.05).unsqueeze(0),
        }

        with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            torch.manual_seed(77)
            with patch("train.MultiPeriodDiscriminator", SmallDiscriminator), \
                    patch("train.MultiScaleDiscriminator", SmallDiscriminator):
                trainer = Trainer(config, torch.device("cpu"), directory, directory)
            self.addCleanup(trainer.writer.close)
            for step in (0, 1001):
                with self.subTest(step=step):
                    trainer.step = step
                    before = trainer.model.vocoder(batch["mels"]).detach()
                    losses = trainer.train_epoch([batch])
                    after = trainer.model.vocoder(batch["mels"]).detach()
                    self.assertTrue(torch.isfinite(after).all())
                    self.assertFalse(torch.equal(before, after))
                    self.assertEqual(losses["disc"] > 0, step == 1001)
