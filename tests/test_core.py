from unittest import TestCase

import numpy as np
import torch

from so_vits_svc_fork.inference.core import RealtimeVC, Svc

SAMPLING_RATE = 44100
HOP_LENGTH = 512


class CopySvc(Svc):
    """Return the input cut to whole hops, which is the length the real model returns."""

    def __init__(self) -> None:
        self.target_sample = SAMPLING_RATE
        self.hop_size = HOP_LENGTH

    def infer(self, speaker, transpose, audio, **kwargs):
        length = len(audio) // HOP_LENGTH * HOP_LENGTH
        return torch.from_numpy(audio[:length].copy()), length


def sine(length: int) -> np.ndarray:
    return (0.5 * np.sin(2 * np.pi * 440 * np.arange(length) / SAMPLING_RATE)).astype(np.float32)


class TestInferSilence(TestCase):
    def test_keeps_the_audio(self):
        for pad_seconds in (0, 0.001, 0.01, 0.5):
            for remainder in (0, 1, 255, 256, 511):
                with self.subTest(pad_seconds=pad_seconds, remainder=remainder):
                    audio = sine(100 * HOP_LENGTH + remainder)
                    result = CopySvc().infer_silence(audio, speaker=0, pad_seconds=pad_seconds)
                    np.testing.assert_array_equal(result, audio)

    def test_keeps_every_chunk(self):
        audio = sine(3 * SAMPLING_RATE)
        for pad_seconds in (0, 0.5):
            with self.subTest(pad_seconds=pad_seconds):
                result = CopySvc().infer_silence(audio, speaker=0, pad_seconds=pad_seconds, max_chunk_seconds=1)
                np.testing.assert_array_equal(result, audio)

    def test_realtime_without_padding(self):
        model = RealtimeVC(
            svc_model=CopySvc(),
            crossfade_len=441,
            additional_infer_before_len=8820,
            additional_infer_after_len=4410,
        )
        block = sine(SAMPLING_RATE // 2)
        for _ in range(3):
            result = model.process(block, speaker=0, transpose=0, pad_seconds=0)
            self.assertEqual(len(result), len(block))
