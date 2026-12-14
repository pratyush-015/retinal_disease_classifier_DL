"""Shared model contract; all image values entering the graph are in [-1, 1]."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZE = 64
CODES = ("CNV", "DME", "Drusen", "Normal")
NAMES = (
    "Choroidal neovascularization",
    "Diabetic macular edema",
    "Drusen",
    "Normal retina",
)


def normalize(images):
    return images.astype(np.float32)[:, None, :, :] / 127.5 - 1.0


def softmax(logits, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    exp = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)
