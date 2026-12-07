"""Tests for Colab notebooks, Drone FPV YOLO dataset exporter, and NavPolicyMLP."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from ml.build_colab_notebooks import generate_all
from ml.export_yolo_dataset import export_yolo_dataset
from ml.nav_policy import build_nav_policy, collect_expert_rollouts


def test_colab_notebooks_valid_json_and_python_syntax(tmp_path) -> None:
    paths = generate_all(out_dir=tmp_path)
    assert len(paths) == 4
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 4
        for cell in data["cells"]:
            if cell["cell_type"] == "code":
                lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
                ast.parse("".join(lines))


def test_export_yolo_dataset_creates_valid_structure(tmp_path) -> None:
    zip_path = export_yolo_dataset(out_dir=tmp_path / "yolo_ds", num_images=20, val_ratio=0.2, create_zip=True)
    assert zip_path.exists()
    assert (tmp_path / "yolo_ds" / "data.yaml").exists()
    train_imgs = list((tmp_path / "yolo_ds" / "images" / "train").glob("*.jpg"))
    val_imgs = list((tmp_path / "yolo_ds" / "images" / "val").glob("*.jpg"))
    assert len(train_imgs) == 16
    assert len(val_imgs) == 4


def test_nav_policy_rollouts_and_forward() -> None:
    obs, acts = collect_expert_rollouts(episodes=2, steps_per_ep=25, seed=7)
    assert obs.shape == (50, 20)
    assert acts.shape == (50, 4)
    policy = build_nav_policy()
    out = policy(torch.from_numpy(obs[:4]))
    assert out.shape == (4, 4)
    assert float(out.abs().max()) <= 1.0 + 1e-5
