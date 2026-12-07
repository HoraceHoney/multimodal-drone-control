"""Train the PyTorch Hand-Sign MLP model on MediaPipe landmark features."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.collect_sign_data import generate_synthetic_csv
from ml.sign_model import SIGN_CLASSES, build_sign_mlp, landmarks_to_features


def load_landmark_csvs(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    class_to_idx = {name: i for i, name in enumerate(SIGN_CLASSES)}

    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if not row or row[0] not in class_to_idx:
                    continue
                coords = [float(v) for v in row[1 : 1 + 42]]
                if len(coords) != 42:
                    continue
                pts = [(coords[i], coords[i + 1]) for i in range(0, 42, 2)]
                xs.append(landmarks_to_features(pts))
                ys.append(class_to_idx[row[0]])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def train_sign_model(
    synth_samples_per_class: int = 600,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
    checkpoint_out: str | Path = "models/sign_mlp.pt",
    plot_out: str | Path = "outputs/sign_mlp_training.png",
) -> dict[str, float]:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    synth_csv = generate_synthetic_csv(
        out_csv="data/sign_landmarks_synth.csv",
        samples_per_class=synth_samples_per_class,
        seed=seed,
    )
    csv_paths = [synth_csv, Path("data/sign_landmarks_webcam.csv")]
    X, y = load_landmark_csvs(csv_paths)

    # Shuffle & split 70% train / 15% val / 15% test
    perm = np_rng.permutation(len(X))
    X, y = X[perm], y[perm]
    n_train = int(0.70 * len(X))
    n_val = int(0.15 * len(X))

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-5)

    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std
    X_test_n = (X_test - mean) / std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = build_sign_mlp(num_classes=len(SIGN_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += len(bx)
        scheduler.step()

        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        with torch.no_grad():
            v_logits = model(torch.from_numpy(X_val_n))
            val_loss = float(criterion(v_logits, torch.from_numpy(y_val)).item())
            val_acc = float((v_logits.argmax(dim=1) == torch.from_numpy(y_val)).float().mean().item())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in {1, 5, 10, 20, epochs}:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        t_logits = model(torch.from_numpy(X_test_n))
        preds = t_logits.argmax(dim=1).numpy()
        test_acc = float((preds == y_test).mean())

    # Confusion matrix
    num_c = len(SIGN_CLASSES)
    cm = np.zeros((num_c, num_c), dtype=np.int32)
    for truth, pred in zip(y_test, preds):
        cm[int(truth), int(pred)] += 1

    # Save checkpoint
    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classes": list(SIGN_CLASSES),
            "mean": mean,
            "std": std,
            "state_dict": best_state,
            "test_acc": test_acc,
        },
        str(ckpt_path),
    )

    # Save training curves & confusion matrix plot
    plot_path = Path(plot_out)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    ep = range(1, epochs + 1)
    ax1.plot(ep, [a * 100 for a in history["train_acc"]], label="Train Acc (%)", color="#22c55e", linewidth=2)
    ax1.plot(ep, [a * 100 for a in history["val_acc"]], label="Val Acc (%)", color="#3b82f6", linewidth=2)
    ax1.set_title(f"SignMLP Training Accuracy (Test Acc: {test_acc*100:.2f}%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title("Test Confusion Matrix")
    ax2.set_xticks(range(num_c))
    ax2.set_yticks(range(num_c))
    ax2.set_xticklabels(SIGN_CLASSES, rotation=45, ha="right", fontsize=8)
    ax2.set_yticklabels(SIGN_CLASSES, fontsize=8)
    for i in range(num_c):
        for j in range(num_c):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    print(f"\nTest Accuracy : {test_acc*100:.2f}% ({len(X_test)} test samples)")
    print(f"Saved Model   : {ckpt_path.resolve()}")
    print(f"Saved Plot    : {plot_path.resolve()}")
    return {"val_acc": best_val_acc, "test_acc": test_acc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch Hand-Sign MLP model")
    parser.add_argument("--samples", type=int, default=600, help="Synthetic samples per class")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs")
    args = parser.parse_args()
    train_sign_model(synth_samples_per_class=args.samples, epochs=args.epochs)
