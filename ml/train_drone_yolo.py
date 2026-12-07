"""Local Sim2Real trainer for Drone-POV YOLOv8n mixing domain-randomized sim + real COCO128."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile

import cv2
import numpy as np

from ml.export_yolo_dataset import export_yolo_dataset

OBSTACLE_COCO_IDS = {1, 2, 3, 5, 7, 11, 13, 56, 57, 58, 60}


def build_mixed_real_sim_dataset(
    sim_dir: str | Path = "data/drone_yolo_dataset",
    coco_dir: str | Path = "data/coco128",
    mixed_dir: str | Path = "data/mixed_drone_yolo",
    min_sim_images: int = 800,
) -> tuple[Path, int, int]:
    """Merge domain-randomized sim FPV frames with real-world COCO128 photographs."""
    sim_root = Path(sim_dir).resolve()
    if not (sim_root / "images" / "train").exists() or len(list((sim_root / "images" / "train").glob("*.jpg"))) < 100:
        export_yolo_dataset(out_dir=sim_root, num_images=min_sim_images, create_zip=False, randomize=True)

    coco_root = Path(coco_dir).resolve()
    coco_zip = coco_root.parent / "coco128.zip"
    if not (coco_root / "images" / "train2017").exists():
        coco_root.parent.mkdir(parents=True, exist_ok=True)
        if not coco_zip.exists():
            print("[Sim2Real] Downloading real-world COCO128 dataset (~7 MB)...")
            urllib.request.urlretrieve("https://ultralytics.com/assets/coco128.zip", str(coco_zip))
        with zipfile.ZipFile(coco_zip, "r") as zf:
            zf.extractall(str(coco_root.parent))

    mix_root = Path(mixed_dir).resolve()
    if mix_root.exists():
        shutil.rmtree(mix_root)
    for sp in ("train", "val"):
        (mix_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (mix_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    sim_count = 0
    for sp in ("train", "val"):
        for img in (sim_root / "images" / sp).glob("*.jpg"):
            shutil.copy2(img, mix_root / "images" / sp / img.name)
            lbl = sim_root / "labels" / sp / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, mix_root / "labels" / sp / lbl.name)
            sim_count += 1

    real_count = 0
    coco_imgs = sorted((coco_root / "images" / "train2017").glob("*.jpg"))
    for idx, img_p in enumerate(coco_imgs):
        lbl_p = coco_root / "labels" / "train2017" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        remapped: list[str] = []
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if cid == 0:
                remapped.append("0 " + " ".join(parts[1:5]))
            elif cid in OBSTACLE_COCO_IDS:
                remapped.append("1 " + " ".join(parts[1:5]))
        if remapped:
            sp = "val" if idx % 5 == 0 else "train"
            shutil.copy2(img_p, mix_root / "images" / sp / f"real_{img_p.name}")
            (mix_root / "labels" / sp / f"real_{img_p.stem}.txt").write_text("\n".join(remapped), encoding="utf-8")
            real_count += 1

    local_yaml = mix_root / "data_local.yaml"
    local_yaml.write_text(
        f"path: {mix_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: person\n"
        f"  1: obstacle\n",
        encoding="utf-8",
    )
    print(f"[Sim2Real] Mixed dataset ready: {sim_count} sim + {real_count} real COCO images -> {mix_root}")
    return local_yaml, sim_count, real_count


def _save_real_sim_preview(model, mix_root: Path, preview_out: Path) -> None:
    val_imgs = sorted((mix_root / "images" / "val").glob("*.jpg"))
    real_imgs = [p for p in val_imgs if p.name.startswith("real_")][:2]
    sim_imgs = [p for p in val_imgs if not p.name.startswith("real_")][:2]
    chosen = real_imgs + sim_imgs
    if len(chosen) < 4:
        return

    tiles = []
    for p in chosen:
        img = cv2.imread(str(p))
        res = model.predict(img, verbose=False, conf=0.30)[0]
        plotted = res.plot()
        tiles.append(cv2.resize(plotted, (480, 360)))

    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    preview_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_out), grid)


def train_drone_yolo(
    epochs: int = 8,
    imgsz: int = 320,
    batch: int = 16,
    checkpoint_out: str | Path = "models/drone_yolov8n.pt",
    plot_out: str | Path = "outputs/yolo_training_results.png",
    preview_out: str | Path = "outputs/yolo_sim2real_preview.png",
) -> dict[str, float]:
    from ultralytics import YOLO  # type: ignore

    local_yaml, sim_count, real_count = build_mixed_real_sim_dataset()
    mix_root = local_yaml.parent

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(local_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        hsv_h=0.02,
        hsv_s=0.70,
        hsv_v=0.45,
        degrees=10.0,
        translate=0.12,
        scale=0.45,
        mosaic=1.0,
        device="cpu",
        workers=0,
        project="runs/drone_yolo",
        name="yolov8n_sim2real",
        exist_ok=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, ckpt_path)

    res_png = save_dir / "results.png"
    if res_png.exists():
        plot_path = Path(plot_out)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(res_png, plot_path)

    trained = YOLO(str(ckpt_path))
    val_metrics = trained.val(data=str(local_yaml), imgsz=imgsz, device="cpu", workers=0, verbose=False)
    _save_real_sim_preview(trained, mix_root, Path(preview_out))

    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    print(f"\nSim2Real Dataset: {sim_count} sim + {real_count} real COCO images")
    print(f"YOLOv8n Val mAP50={map50:.4f} | mAP50-95={map50_95:.4f}")
    print(f"Saved Model     : {ckpt_path.resolve()}")
    print(f"Saved Preview   : {Path(preview_out).resolve()}")
    return {"map50": map50, "map50_95": map50_95, "sim_count": float(sim_count), "real_count": float(real_count)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sim2Real Drone-POV YOLOv8n locally")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train_drone_yolo(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
