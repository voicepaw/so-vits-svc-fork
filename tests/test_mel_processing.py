from types import SimpleNamespace
from unittest import TestCase

import torch


class TestMelProcessing(TestCase):
    def test_out_of_range_values_are_logged(self):
        from so_vits_svc_fork.modules.mel_processing import LOG, spectrogram_torch

        hps = SimpleNamespace(data=SimpleNamespace(filter_length=64, hop_length=16, win_length=64))
        audio = torch.linspace(-2.0, 3.0, 256)[None]
        with self.assertLogs(LOG, "INFO") as logs:
            spec = spectrogram_torch(audio, hps)

        self.assertEqual([r.getMessage() for r in logs.records], ["min value is -2.0", "max value is 3.0"])
        self.assertEqual(spec.shape[1], 33)
