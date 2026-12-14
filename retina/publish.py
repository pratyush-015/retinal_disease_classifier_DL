"""Refresh the self-contained static site after evaluating a checkpoint."""

from pathlib import Path
from shutil import copyfile

from .common import ROOT


def sync(run: Path, results: Path, site: Path):
    for name in ("retinal.onnx", "inference.json"):
        copyfile(run / name, site / name)
    copyfile(results / "metrics.json", site / "metrics.json")


if __name__ == "__main__":
    sync(ROOT / "artifacts", ROOT / "results", ROOT / "docs")
