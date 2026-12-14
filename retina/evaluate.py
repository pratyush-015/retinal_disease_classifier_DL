"""Fit the comparator and temperature, test the frozen model, and verify its ONNX export."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import CODES, ROOT, SIZE, normalize, softmax
from .data import DEFAULT_DATA, MD5, download, image_hashes
from .model import RetinalCNN
from .train import logits_for


def handcrafted(images):
    """Four statistics on each non-overlapping 8x8 cell; batch to bound memory."""

    def blocks(z):
        return z.reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4)

    features = []
    for start in range(0, len(images), 128):
        x = images[start : start + 128].astype("float32") / 255
        gx = np.abs(np.diff(x, axis=2, append=x[:, :, -1:]))
        gy = np.abs(np.diff(x, axis=1, append=x[:, -1:, :]))
        fields = [
            blocks(x).mean((-2, -1)),
            blocks(x).std((-2, -1)),
            blocks(gx).mean((-2, -1)),
            blocks(gy).mean((-2, -1)),
        ]
        features.append(np.stack(fields, 1).reshape(len(x), -1))
    return np.concatenate(features)


def calibration_bins(y, p, bins=10):
    conf = p.max(1)
    hit = p.argmax(1) == y
    ids = np.minimum((conf * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = ids == i
        if mask.any():
            rows.append(
                {
                    "bin": i,
                    "n": int(mask.sum()),
                    "confidence": float(conf[mask].mean()),
                    "accuracy": float(hit[mask].mean()),
                }
            )
    return rows


def summarize(y, p):
    pred = p.argmax(1)
    rows = calibration_bins(y, p)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "macro_auc": roc_auc_score(y, p, multi_class="ovr", average="macro"),
        "nll": log_loss(y, p),
        "ece": sum(r["n"] * abs(r["confidence"] - r["accuracy"]) for r in rows)
        / len(y),
        "bins": rows,
        "confusion": confusion_matrix(y, pred).tolist(),
        "per_class": classification_report(
            y, pred, target_names=CODES, output_dict=True
        ),
    }


def wilson(hits, n):
    z = NormalDist().inv_cdf(0.975)
    p = hits / n
    denom = 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(p + z * z / (2 * n) - half) / denom, (p + z * z / (2 * n) + half) / denom]


def evaluate(args):
    torch.set_num_threads(2)
    download(args.data)
    run, out = args.run, args.results
    out.mkdir(parents=True, exist_ok=True)
    with np.load(run / "partitions.npz") as ids, np.load(args.data) as data:
        tr, sel, cal = (ids[s] for s in ("train", "selection", "calibration"))
        xtr, ytr = data["train_images"][tr], data["train_labels"].ravel()[tr]
        xv, yv = data["val_images"], data["val_labels"].ravel()
        xt, yt = data["test_images"], data["test_labels"].ravel()
    model = RetinalCNN()
    model.load_state_dict(
        torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    cal_logits = logits_for(model, torch.from_numpy(normalize(xv[cal])), "cpu")
    fit = minimize_scalar(
        lambda t: log_loss(yv[cal], softmax(cal_logits, t)),
        bounds=(0.25, 5),
        method="bounded",
    )
    if not fit.success:
        raise RuntimeError("Temperature fit failed")
    temperature = float(fit.x)
    base = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    base.fit(handcrafted(xtr), ytr)
    base_probs = base.predict_proba(handcrafted(xt))
    with torch.inference_mode():
        torch.onnx.export(
            model,
            torch.zeros(1, 1, SIZE, SIZE),
            str(run / "retinal.onnx"),
            input_names=["image"],
            output_names=["logits", "class_maps"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={
                name: {0: "batch"} for name in ("image", "logits", "class_maps")
            },
        )
    onnx.checker.check_model(str(run / "retinal.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(run / "retinal.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inputs = normalize(xt)
    deployed = np.concatenate(
        [session.run(["logits"], {"image": b})[0] for b in np.array_split(inputs, 16)]
    )
    native = logits_for(model, torch.from_numpy(inputs), "cpu")
    parity = float(np.max(np.abs(deployed - native)))
    np.testing.assert_allclose(deployed, native, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(deployed.argmax(1), native.argmax(1))
    prob = softmax(deployed, temperature)
    raw = softmax(deployed)
    train_hash, select_hash, cal_hash = (
        set(image_hashes(s)) for s in (xtr, xv[sel], xv[cal])
    )
    test_hash = image_hashes(xt)
    overlap = {
        "test_rows_matching_train": sum(h in train_hash for h in test_hash),
        "test_rows_matching_selection": sum(h in select_hash for h in test_hash),
        "test_rows_matching_calibration": sum(h in cal_hash for h in test_hash),
        "selection_unique_matching_train": len(select_hash & train_hash),
        "calibration_unique_matching_train": len(cal_hash & train_hash),
        "calibration_unique_matching_selection": len(select_hash & cal_hash),
        "test_repeated_rows": len(yt) - len(set(test_hash)),
    }
    seen = train_hash | select_hash | cal_hash
    keep = np.array([h not in seen for h in test_hash])
    _, unique_ix = np.unique(np.array(test_hash, dtype="V32"), return_index=True)
    unique_ix = np.sort(unique_ix)
    test_labels_by_hash = {}
    for key, label in zip(test_hash, yt):
        test_labels_by_hash.setdefault(key, set()).add(int(label))
    overlap["conflicting_test_pixel_groups"] = sum(
        len(group) > 1 for group in test_labels_by_hash.values()
    )
    metrics = {
        "unique_test_rows": len(unique_ix),
        "unique_test": summarize(yt[unique_ix], prob[unique_ix]),
        "dataset_md5": MD5,
        "counts": {
            "train": len(tr),
            "selection": len(sel),
            "calibration": len(cal),
            "test": len(yt),
        },
        "temperature": temperature,
        "exported_max_abs_logit_error": parity,
        "exact_pixel_audit": overlap,
        "test": summarize(yt, prob),
        "baseline": summarize(yt, base_probs),
        "unscaled_test": summarize(yt, raw),
        "calibration_before": summarize(yv[cal], softmax(cal_logits)),
        "calibration_after": summarize(yv[cal], softmax(cal_logits, temperature)),
        "test_accuracy_95_wilson": wilson(np.sum(yt == prob.argmax(1)), len(yt)),
        "clean_test_rows": int(keep.sum()),
        "clean_test": summarize(yt[keep], prob[keep]),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    manifest = {
        "dataset": "OCTMNIST 64",
        "size": SIZE,
        "classes": list(CODES),
        "temperature": temperature,
        "onnx_sha256": hashlib.sha256((run / "retinal.onnx").read_bytes()).hexdigest(),
    }
    (run / "inference.json").write_text(json.dumps(manifest, indent=2))
    with (out / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "official_index",
                "reference",
                "prediction",
                "baseline_prediction",
                "no_exact_match_in_development",
                *["p_" + s for s in CODES],
            ]
        )
        for i in range(len(yt)):
            writer.writerow(
                [
                    i,
                    CODES[yt[i]],
                    CODES[prob[i].argmax()],
                    CODES[base_probs[i].argmax()],
                    int(keep[i]),
                    *prob[i],
                ]
            )
    print("CNN", {k: metrics["test"][k] for k in ("accuracy", "macro_f1", "macro_auc")})
    print(
        "Baseline",
        {k: metrics["baseline"][k] for k in ("accuracy", "macro_f1", "macro_auc")},
    )
    print("Export parity", parity, "Temperature", temperature, "Audit", overlap)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--run", type=Path, default=ROOT / "artifacts")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    evaluate(p.parse_args())
