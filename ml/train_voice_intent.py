"""Generate natural-language drone voice dataset and train VoiceIntentMLP."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.voice_model import INTENT_CLASSES, VOICE_FEATURE_DIM, build_voice_mlp, text_to_features

INTENT_TEMPLATES: dict[str, list[str]] = {
    "ESTOP": [
        "emergency stop", "e stop", "estop", "kill motors", "abort flight",
        "shut down motors immediately", "stop everything now", "cut power",
        "panic stop", "emergency abort", "kill the drone", "halt immediately",
    ],
    "TAKEOFF": [
        "take off", "takeoff", "launch", "launch drone", "lift off",
        "start flying", "get airborne", "rise into hover", "arm and takeoff",
        "take to the air", "fly up and hover", "begin flight",
    ],
    "LAND": [
        "land", "land now", "touch down", "descend and land", "bring it down",
        "return to ground", "land the drone", "set down safely", "drop to ground",
        "end flight and land", "come down now", "initiate landing",
    ],
    "HOVER": [
        "hover", "hold position", "stay there", "freeze", "stop moving",
        "pause flight", "hold steady", "remain in place", "keep hovering",
        "brake and hover", "stay in position", "stop and hold",
    ],
    "FOLLOW_START": [
        "follow me", "follow person", "start following", "track person",
        "lock onto person", "follow the human", "keep following me",
        "enable follow mode", "track target", "chase the person", "pursue target",
    ],
    "FOLLOW_STOP": [
        "stop following", "unfollow", "cancel follow", "stop tracking",
        "release target lock", "exit follow mode", "disable tracking",
        "quit following me", "leave target alone", "end tracking",
    ],
    "TAIL_COME_CLOSE": [
        "come close", "come closer and listen", "listen to commands",
        "approach me", "fly closer and listen", "stay closer",
        "come here and listen", "get close to me", "listen mode",
    ],
    "TAIL_MONITOR_RANGE": [
        "stay in range", "monitor from range", "keep distance",
        "back to monitor", "keep your distance", "stay back and monitor",
        "monitor mode", "resume tailing distance", "fly back to range",
    ],
    "MOVE_LEFT": [
        "move left", "go left", "strafe left", "shift left", "slide left",
        "fly to the left", "step left", "head left", "drift left", "left a bit",
    ],
    "MOVE_RIGHT": [
        "move right", "go right", "strafe right", "shift right", "slide right",
        "fly to the right", "step right", "head right", "drift right", "right a bit",
    ],
    "MOVE_FORWARD": [
        "move forward", "go forward", "forward", "come closer", "fly ahead",
        "advance forward", "push forward", "go straight", "fly closer", "move ahead",
    ],
    "MOVE_BACK": [
        "move back", "go back", "backward", "back up", "fly backward",
        "reverse", "step back", "pull back", "retreat", "move further away",
    ],
    "MOVE_UP": [
        "move up", "go up", "climb", "higher", "gain altitude", "fly higher",
        "ascend higher", "increase height", "raise altitude", "up a little",
    ],
    "MOVE_DOWN": [
        "move down", "go down", "descend", "lower", "lose altitude", "fly lower",
        "drop altitude", "decrease height", "come lower", "down a little",
    ],
    "TURN_LEFT": [
        "turn left", "rotate left", "yaw left", "pan left", "spin left",
        "look to the left", "face left", "pivot left", "rotate counter clockwise",
    ],
    "TURN_RIGHT": [
        "turn right", "rotate right", "yaw right", "pan right", "spin right",
        "look to the right", "face right", "pivot right", "rotate clockwise",
    ],
    "CONFIRM": [
        "confirm", "yes", "proceed", "yes do it", "approved", "go ahead",
        "affirmative", "confirm action", "okay proceed", "execute it",
    ],
    "CANCEL": [
        "cancel", "never mind", "no", "abort command", "forget it",
        "negative", "cancel that", "do not do that", "skip it", "belay that",
    ],
    "NONE": [
        "hello how are you doing today", "what is the weather outside",
        "check battery status please", "nice sunny day in the park",
        "the camera looks clear", "tell me a joke about robots",
        "my friend walked past the store", "turn on the coffee maker",
        "open the landing page on chrome", "follow up with the team tomorrow",
        "i left my keys on the table", "look at that building over there",
        "good morning everyone", "testing microphone audio levels",
        "how fast is the simulation running", "save the report for later",
    ],
}

PREFIXES = ("", "", "", "please ", "hey ", "can you ", "drone ", "now ", "kindly ")
SUFFIXES = ("", "", "", " please", " now", " right now")


def _corrupt_asr(text: str, rng: random.Random) -> str:
    """Simulate mild ASR character drop or adjacent swap."""
    if len(text) < 5:
        return text
    chars = list(text)
    idx = rng.randint(1, len(chars) - 2)
    if rng.random() < 0.5 and chars[idx] != " ":
        chars.pop(idx)
    elif chars[idx] != " " and chars[idx + 1] != " ":
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def generate_voice_dataset(
    out_csv: str | Path = "data/voice_intents.csv",
    samples_per_class: int = 240,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        for label in INTENT_CLASSES:
            templates = INTENT_TEMPLATES[label]
            for i in range(samples_per_class):
                base = templates[i % len(templates)]
                if label == "NONE":
                    utterance = base
                else:
                    utterance = f"{rng.choice(PREFIXES)}{base}{rng.choice(SUFFIXES)}".strip()
                if i >= len(templates) and rng.random() < 0.25:
                    utterance = _corrupt_asr(utterance, rng)
                writer.writerow([label, utterance])
    return out_path


def train_voice_model(
    samples_per_class: int = 240,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    checkpoint_out: str | Path = "models/voice_intent_mlp.pt",
    plot_out: str | Path = "outputs/voice_intent_training.png",
) -> dict[str, float]:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    csv_path = generate_voice_dataset(samples_per_class=samples_per_class, seed=seed)
    class_to_idx = {c: i for i, c in enumerate(INTENT_CLASSES)}

    xs: list[np.ndarray] = []
    ys: list[int] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for label, text in reader:
            if label in class_to_idx:
                xs.append(text_to_features(text))
                ys.append(class_to_idx[label])

    X = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    perm = np_rng.permutation(len(X))
    X, y = X[perm], y[perm]

    n_train = int(0.70 * len(X))
    n_val = int(0.15 * len(X))
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = build_voice_mlp(num_classes=len(INTENT_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        correct = 0
        total = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += len(bx)
        scheduler.step()
        train_acc = correct / max(total, 1)

        model.eval()
        with torch.no_grad():
            v_logits = model(torch.from_numpy(X_val))
            val_acc = float((v_logits.argmax(dim=1) == torch.from_numpy(y_val)).float().mean().item())

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in {1, 5, 15, epochs}:
            print(f"Epoch {epoch:02d}/{epochs} | train_acc={train_acc*100:.2f}% | val_acc={val_acc*100:.2f}%")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        preds = model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
        test_acc = float((preds == y_test).mean())

    num_c = len(INTENT_CLASSES)
    cm = np.zeros((num_c, num_c), dtype=np.int32)
    for t, p in zip(y_test, preds):
        cm[int(t), int(p)] += 1

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "classes": list(INTENT_CLASSES),
            "feature_dim": VOICE_FEATURE_DIM,
            "state_dict": best_state,
            "test_acc": test_acc,
        },
        str(ckpt_path),
    )

    plot_path = Path(plot_out)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    ep = range(1, epochs + 1)
    ax1.plot(ep, [a * 100 for a in history["train_acc"]], label="Train Acc (%)", color="#22c55e", linewidth=2)
    ax1.plot(ep, [a * 100 for a in history["val_acc"]], label="Val Acc (%)", color="#3b82f6", linewidth=2)
    ax1.set_title(f"VoiceIntentMLP Training (Test Acc: {test_acc*100:.2f}%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title("Test Confusion Matrix (17 Intents)")
    ax2.set_xticks(range(num_c))
    ax2.set_yticks(range(num_c))
    ax2.set_xticklabels(INTENT_CLASSES, rotation=55, ha="right", fontsize=7)
    ax2.set_yticklabels(INTENT_CLASSES, fontsize=7)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    print(f"\nTest Accuracy : {test_acc*100:.2f}% ({len(X_test)} test samples)")
    print(f"Saved Model   : {ckpt_path.resolve()}")
    print(f"Saved Plot    : {plot_path.resolve()}")
    return {"val_acc": best_val_acc, "test_acc": test_acc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch Voice Intent MLP")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    train_voice_model(samples_per_class=args.samples, epochs=args.epochs)
