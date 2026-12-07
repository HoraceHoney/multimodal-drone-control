"""Train NavPolicyMLP via expert SimWorld rollouts + close-obstacle augmentation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.nav_policy import NAV_OBS_DIM, build_nav_policy, collect_expert_rollouts


def _generate_edge_case_samples(count: int = 3500, seed: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Generate dense close-obstacle avoidance + target-centering edge cases."""
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []

    for _ in range(count):
        vis = 1.0 if rng.random() < 0.85 else 0.0
        err_x = float(rng.uniform(-1.0, 1.0)) if vis else 0.0
        err_y = float(rng.uniform(-0.8, 0.8)) if vis else 0.0
        err_d = float(rng.uniform(-0.4, 0.4)) if vis else 0.0
        rays = rng.uniform(0.35, 1.0, size=16).astype(np.float32)

        if rng.random() < 0.70:
            c_idx = int(rng.integers(0, 16))
            d_min = float(rng.uniform(0.08, 0.44))
            for k in (-1, 0, 1):
                rays[(c_idx + k) % 16] = min(rays[(c_idx + k) % 16], d_min + abs(k) * 0.06)

        vx = (1.6 * err_d if abs(err_d) > 0.06 else 0.0) if vis else 0.0
        vy = 0.0
        vz = (0.7 * err_y if abs(err_y) > 0.06 else 0.0) if vis else 0.0
        yaw = (42.0 * err_x if abs(err_x) > 0.06 else 0.0) if vis else 0.0

        for i, r_norm in enumerate(rays):
            if r_norm < 0.45:
                ang = (2.0 * math.pi * i) / 16.0
                s = ((0.45 - r_norm) / 0.45) ** 1.4
                vx -= math.cos(ang) * 1.15 * s - math.sin(ang) * 0.5 * s
                vy -= math.sin(ang) * 1.15 * s + math.cos(ang) * 0.5 * s

        obs_list.append(np.array([err_x, err_y, err_d, vis, *rays], dtype=np.float32))
        act_list.append(np.clip([vx / 0.85, vy / 0.85, vz / 0.5, yaw / 45.0], -1.0, 1.0).astype(np.float32))

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def train_nav_policy(
    episodes: int = 24,
    steps_per_ep: int = 160,
    edge_samples: int = 3500,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 42,
    checkpoint_out: str | Path = "models/nav_policy.pt",
    plot_out: str | Path = "outputs/nav_policy_training.png",
) -> dict[str, float]:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    obs_roll, act_roll = collect_expert_rollouts(episodes=episodes, steps_per_ep=steps_per_ep, seed=seed)
    obs_edge, act_edge = _generate_edge_case_samples(count=edge_samples, seed=seed + 59)

    X = np.concatenate([obs_roll, obs_edge], axis=0)
    Y = np.concatenate([act_roll, act_edge], axis=0)
    assert X.shape[1] == NAV_OBS_DIM

    perm = np_rng.permutation(len(X))
    X, Y = X[perm], Y[perm]

    n_train = int(0.80 * len(X))
    n_val = int(0.10 * len(X))
    X_tr, Y_tr = X[:n_train], Y[:n_train]
    X_va, Y_va = X[n_train : n_train + n_val], Y[n_train : n_train + n_val]
    X_te, Y_te = X[n_train + n_val :], Y[n_train + n_val :]

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = build_nav_policy()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss()

    history = {"train_loss": [], "val_loss": []}
    best_val = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum = 0.0
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            tr_sum += float(loss.item()) * len(bx)
        sched.step()
        tr_loss = tr_sum / max(len(X_tr), 1)

        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(torch.from_numpy(X_va)), torch.from_numpy(Y_va)).item())

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep in {1, 10, 25, epochs}:
            print(f"Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        preds = model(torch.from_numpy(X_te)).numpy()
        test_mae = float(np.mean(np.abs(preds - Y_te)))
        test_loss = float(crit(torch.from_numpy(preds), torch.from_numpy(Y_te)).item())

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "scales": (0.85, 0.85, 0.5, 45.0),
            "val_loss": best_val,
            "test_mae": test_mae,
        },
        str(ckpt_path),
    )

    plot_path = Path(plot_out)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    ep_axis = range(1, epochs + 1)
    ax1.plot(ep_axis, history["train_loss"], label="Train SmoothL1", color="#22c55e", linewidth=2)
    ax1.plot(ep_axis, history["val_loss"], label="Val SmoothL1", color="#3b82f6", linewidth=2)
    ax1.set_title(f"NavPolicyMLP Loss (Test MAE: {test_mae:.4f})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Smooth L1 Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.scatter(Y_te[:400, 0], preds[:400, 0], alpha=0.45, s=14, label="vx (norm)", color="#ef4444")
    ax2.scatter(Y_te[:400, 3], preds[:400, 3], alpha=0.45, s=14, label="yaw_rate (norm)", color="#06b6d4")
    ax2.plot([-1, 1], [-1, 1], "k--", alpha=0.6)
    ax2.set_title("Expert vs Neural Policy (Test Split)")
    ax2.set_xlabel("Expert Action")
    ax2.set_ylabel("Predicted Action")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    print(f"\nDataset Size  : {len(X)} samples ({len(obs_roll)} rollout + {len(obs_edge)} edge)")
    print(f"Test Loss/MAE : loss={test_loss:.5f} | mae={test_mae:.4f}")
    print(f"Saved Model   : {ckpt_path.resolve()}")
    print(f"Saved Plot    : {plot_path.resolve()}")
    return {"val_loss": best_val, "test_mae": test_mae}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PyTorch Navigation & Obstacle Avoidance Policy")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    train_nav_policy(episodes=args.episodes, epochs=args.epochs)
