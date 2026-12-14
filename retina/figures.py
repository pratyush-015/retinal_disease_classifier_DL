"""Regenerate the paper figures from the final weights and recorded experiment."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .common import CODES, ROOT
from .data import DEFAULT_DATA, download
from .inference import Predictor


def main(path):
    download(path)
    out = ROOT / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(4.4, 1.25), constrained_layout=True)
    for ax, label in zip(axes, CODES):
        im = Image.open(ROOT / "docs/examples" / (label.lower() + ".png"))
        ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.savefig(out / "examples.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)

    with (ROOT / "artifacts/history.csv").open() as f:
        history = list(csv.DictReader(f))
    ep = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.78), constrained_layout=True)
    for key, title, color in (
        ("train_loss", "Training", "#137466"),
        ("val_loss", "Selection", "#a84924"),
    ):
        axes[0].plot(
            ep,
            [float(row[key]) for row in history],
            label=title,
            color=color,
            linewidth=1.5,
        )
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend(frameon=False, fontsize=7)
    score = [float(row["val_macro_f1"]) for row in history]
    axes[1].plot(ep, score, color="#305384", linewidth=1.6)
    ix = np.argmax(score)
    axes[1].scatter(ep[ix], score[ix], color="#a84924", s=15, zorder=4)
    axes[1].set_ylabel("Selection macro F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks([1, 5, 10, 14])
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "learning.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    cm = np.asarray(metrics["test"]["confusion"])
    fig, ax = plt.subplots(figsize=(3.25, 2.32), constrained_layout=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=250, aspect="auto")
    ax.set_xticks(range(4), CODES)
    ax.set_yticks(range(4), CODES)
    ax.set(xlabel="Predicted label", ylabel="Reference label")
    for i, j in np.ndindex(cm.shape):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > 125 else "#15253e",
        )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(out / "confusion.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    with (ROOT / "results/test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    true, pred = np.unravel_index(errors.argmax(), errors.shape)
    row = next(
        r
        for r in rows
        if r["reference"] == CODES[true] and r["prediction"] == CODES[pred]
    )
    ix = int(row["official_index"])
    with np.load(path) as data:
        pixels = data["test_images"][ix]
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    result = Predictor().predict(buffer.getvalue())
    overlay = Image.open(
        io.BytesIO(base64.b64decode(result["activation_overlay"].split(",")[1]))
    )
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.55), constrained_layout=True)
    axes[0].imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[1].imshow(overlay, interpolation="nearest")
    for ax, title in zip(axes, [f"Reference: {CODES[true]}", f"Map for {CODES[pred]}"]):
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.savefig(out / "error.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA, type=Path)
    main(parser.parse_args().data)
