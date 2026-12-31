"""Fast checks for the public assets. No GPU or network access required."""

import os
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"


class TestShot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = Path.cwd()
        sys.path.insert(0, str(WORK))
        try:
            os.chdir(WORK)
            import motion

            cls.m = motion
        finally:
            os.chdir(old)
            sys.path.pop(0)

    def test_timeline(self):
        m = self.m
        self.assertEqual(m.N, 902)
        self.assertEqual(
            [m.action(i) for i in (0, 165, 390, 630, 901)],
            [(0, 8), (10, 8), (0, 8), (10, 8), (0, 8)],
        )
        for forward, reverse in ((0, 1), (2, 3)):
            for start, end in zip(m.beat[forward], m.beat[reverse]):
                for j in range(-4, 5):
                    self.assertEqual(m.action(start + j), m.action(end - j))

    def test_tracks(self):
        m = self.m
        for x, shape in [(m.H, (902, 21, 2)), (m.M, (902, 2, 3)), (m.arm, (902, 4))]:
            self.assertEqual(x.shape, shape)
            self.assertTrue(np.isfinite(x).all())

    def test_media(self):
        cap = cv.VideoCapture(str(ROOT / "assets" / "plate.mp4"))
        try:
            self.assertEqual(round(cap.get(cv.CAP_PROP_FRAME_COUNT)), 902)
            self.assertAlmostEqual(cap.get(cv.CAP_PROP_FPS), 60, places=2)
            ok, image = cap.read()
            self.assertTrue(ok)
            self.assertEqual(image.shape, (2160, 3840, 3))
        finally:
            cap.release()
        fs, samples = wavfile.read(WORK / "sfx.wav")
        self.assertEqual(fs, 48000)
        self.assertEqual(samples.shape, (902 * 800, 2))
        self.assertLessEqual(np.abs(samples).max(), 1)

    def test_maps(self):
        with np.load(WORK / "revision/material.npz", allow_pickle=False) as m:
            self.assertEqual(set(m.files), {"grain", "chamber", "chroma"})
            for name in m:
                self.assertEqual(
                    m[name].shape, (480, 512) if name == "grain" else (576, 576)
                )
                self.assertTrue(np.isfinite(m[name]).all())


if __name__ == "__main__":
    unittest.main()
