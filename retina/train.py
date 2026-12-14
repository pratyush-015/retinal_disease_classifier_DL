"""Train on a reproducible balanced cohort and choose the checkpoint by validation macro-F1."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .common import ROOT, normalize
from .data import DEFAULT_DATA, download, partitions
from .model import RetinalCNN


def batches(images, labels):
    return (
        torch.from_numpy(normalize(images)).contiguous(
            memory_format=torch.channels_last
        ),
        torch.from_numpy(labels.astype(np.int64)),
    )


@torch.inference_mode()
def logits_for(model, images, device, batch=128):
    model.eval()
    return torch.cat(
        [model(x.to(device))[0].cpu() for x in images.split(batch)]
    ).numpy()


def train(args):
    download(args.data)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    with np.load(args.data) as data:
        ty = data["train_labels"].ravel()
        vy = data["val_labels"].ravel()
        tx, validation = data["train_images"], data["val_images"]
        split = partitions(tx, ty, validation, vy, args.seed)
        ix = split["train"]
        vx = split["selection"]
        x, y = batches(tx[ix], ty[ix])
        v, vlabels = batches(validation[vx], vy[vx])
        del tx, validation
    run = args.run
    run.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(run / "partitions.npz", **split)
    model = RetinalCNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.00012
    )
    criterion = nn.CrossEntropyLoss()
    history, best_score = [], -1
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        loss_sum = 0.0
        lr = optimizer.param_groups[0]["lr"]
        for indices in torch.randperm(len(y)).split(args.batch):
            xb, yb = x[indices].to(device), y[indices].to(device)
            if torch.rand(()).item() < 0.5:
                xb = xb.flip([-1])
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
        schedule.step()
        val_logits = logits_for(model, v, device)
        val_f1 = f1_score(vlabels, val_logits.argmax(1), average="macro")
        val_loss = criterion(torch.from_numpy(val_logits), vlabels).item()
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": loss_sum / len(y),
            "val_loss": val_loss,
            "val_macro_f1": float(val_f1),
            "seconds": round(time.monotonic() - started, 2),
        }
        history.append(row)
        if val_f1 > best_score:
            best_score = val_f1
            torch.save(model.state_dict(), run / "best.pt")
            (run / "training.json").write_text(
                json.dumps(
                    {
                        "best_epoch": epoch,
                        "validation_macro_f1": val_f1,
                        "seed": args.seed,
                        "epochs": args.epochs,
                        "batch_size": args.batch,
                        "device": str(device),
                        "threads": args.threads,
                        "torch": str(torch.__version__),
                        "parameters": sum(p.numel() for p in model.parameters()),
                    },
                    indent=2,
                )
            )
        with (run / "history.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(
            f"Epoch {epoch:02}  loss {row['train_loss']:.3f}  val F1 {val_f1:.4f}  {row['seconds']} s",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DEFAULT_DATA, type=Path)
    p.add_argument("--run", default=ROOT / "artifacts", type=Path)
    p.add_argument("--seed", type=int, default=62)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(p.parse_args())
