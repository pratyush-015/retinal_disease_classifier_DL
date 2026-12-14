"""Fetch the immutable benchmark release and generate seeded, disjoint partitions."""

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from .common import ROOT

URL = "https://zenodo.org/records/10519652/files/octmnist_64.npz?download=1"
MD5 = "e229e9440236b774d9f0dfef9d07bdaf"
DEFAULT_DATA = ROOT / "data" / "octmnist_64.npz"


def verify(path):
    with open(path, "rb") as f:
        checksum = hashlib.file_digest(f, "md5").hexdigest()
    if checksum != MD5:
        raise ValueError(f"Unexpected OCTMNIST checksum: {checksum}")


def download(path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        urllib.request.urlretrieve(URL, tmp)
        verify(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def image_hashes(images):
    return [hashlib.sha256(image.tobytes()).digest() for image in images]


def partitions(train_images, train_labels, val_images, val_labels, seed):
    train_keys = image_hashes(train_images)
    val_keys = image_hashes(val_images)
    first_label, conflicting = {}, set()
    for keys, labels in ((train_keys, train_labels), (val_keys, val_labels)):
        for key, label in zip(keys, labels):
            if first_label.setdefault(key, label) != label:
                conflicting.add(key)
    # Reserve each exact pixel array for only one development role.
    used = set(conflicting)
    rng = np.random.default_rng(seed)

    def select(keys, labels, n):
        selected = []
        for label in range(4):
            count = 0
            for index in rng.permutation(np.flatnonzero(labels == label)):
                key = keys[index]
                if key in used:
                    continue
                used.add(key)
                selected.append(index)
                count += 1
                if count == n:
                    break
            if count != n:
                raise ValueError(f"Insufficient unique scans for class {label}")
        return np.sort(selected)

    return {
        "train": select(train_keys, train_labels, 4000),
        "selection": select(val_keys, val_labels, 300),
        "calibration": select(val_keys, val_labels, 300),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    download(args.data)
    print(f"Verified {args.data}")
