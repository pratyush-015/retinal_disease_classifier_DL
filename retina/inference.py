"""Inference and image rendering with the exported graph, without a training runtime."""

import base64
import hashlib
import io
import json

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from .common import CODES, NAMES, ROOT, SIZE, normalize, softmax

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000


def prepare(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Use a PNG or JPEG smaller than 8 MiB.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"JPEG", "PNG"}:
                raise ValueError("Use a single-frame PNG or JPEG.")
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("Use one scan per image.")
            if im.width * im.height > MAX_PIXELS or min(im.size) < 32:
                raise ValueError(
                    "Use an image at least 32 pixels per side and at most 12 megapixels."
                )
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
            thumb = np.asarray(rgb.resize((64, 64)), dtype=np.int16)
            if (thumb.max(2) - thumb.min(2)).mean() > 14:
                raise ValueError(
                    "Use a grayscale retinal OCT B-scan. Color photographs are unsupported."
                )
            gray = ImageOps.fit(
                rgb.convert("L"), (SIZE, SIZE), method=Image.Resampling.BILINEAR
            )
            pixels = np.asarray(gray).copy()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("This file could not be read as a PNG or JPEG scan.") from exc
    if pixels.std() < 3:
        raise ValueError("The image has too little grayscale variation to analyze.")
    return pixels


def png_uri(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def overlay(pixels, class_map):
    # Subtracting the constant head bias leaves relative spatial evidence unchanged.
    lo, hi = class_map.min(), class_map.max()
    if hi - lo < 1e-8:
        return np.repeat(pixels[..., None], 3, axis=-1)
    unit = (class_map - lo) / (hi - lo)
    heat = np.asarray(
        Image.fromarray(unit).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )
    knots = [0.0, 0.4, 0.7, 1.0]
    palette = np.asarray([[34, 43, 76], [23, 139, 145], [244, 172, 56], [255, 93, 56]])
    rgb = np.stack([np.interp(heat, knots, c) for c in palette.T], axis=-1)
    alpha = (0.12 + 0.57 * heat)[..., None]
    return np.rint((1 - alpha) * pixels[..., None] + alpha * rgb).astype(np.uint8)


class Predictor:
    def __init__(self, directory=ROOT / "artifacts"):
        props = json.loads((directory / "inference.json").read_text())
        graph = directory / "retinal.onnx"
        if props["classes"] != list(CODES) or props["size"] != SIZE:
            raise RuntimeError(
                "Model configuration does not match the inference contract"
            )
        if hashlib.sha256(graph.read_bytes()).hexdigest() != props["onnx_sha256"]:
            raise RuntimeError("Exported graph checksum mismatch")
        self.temperature = float(props["temperature"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(graph), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def predict(self, raw):
        pixels = prepare(raw)
        logits, maps = self.session.run(None, {"image": normalize(pixels[None])})
        probs = softmax(logits, self.temperature)[0]
        index = int(probs.argmax())
        return {
            "prediction": CODES[index],
            "name": NAMES[index],
            "scores": {name: float(p) for name, p in zip(CODES, probs)},
            "input_preview": png_uri(pixels),
            "activation_overlay": png_uri(overlay(pixels, maps[0, index])),
            "input_size": SIZE,
        }
