"""Export labeled Drone-POV FPV images + YOLO bounding boxes from SimWorld for Colab training."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import shutil
import zipfile

import cv2
import numpy as np

from sim_world.world import SimWorld


def _apply_camera_domain_randomization(frame: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic camera brightness, contrast, motion blur, and sensor noise."""
    alpha = rng.uniform(0.75, 1.30)  # contrast
    beta = rng.uniform(-25.0, 25.0)  # brightness
    aug = np.clip(frame.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        ksize = rng.choice([3, 5])
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[ksize // 2, :] = 1.0 / ksize
        else:
            kernel[:, ksize // 2] = 1.0 / ksize
        aug = cv2.filter2D(aug, -1, kernel)

    if rng.random() < 0.50:
        sigma = rng.uniform(2.0, 9.0)
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0.0, sigma, size=aug.shape)
        aug = np.clip(aug.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return aug


def _project_bbox_3d(
    world: SimWorld,
    wx: float,
    wy: float,
    radius: float,
    height: float,
    drone_x: float,
    drone_y: float,
    drone_z: float,
    drone_yaw_deg: float,
    width: int,
    height_px: int,
    focal_px: float = 470.0,
) -> tuple[float, float, float, float] | None:
    """Return normalized YOLO (cx, cy, w, h) if visible in front of drone camera."""
    base = world._project_point(wx, wy, 0.0, drone_x, drone_y, drone_z, drone_yaw_deg, width, height_px, focal_px)
    top = world._project_point(wx, wy, height, drone_x, drone_y, drone_z, drone_yaw_deg, width, height_px, focal_px)
    if base is None or top is None:
        return None
    bu, bv, depth = base
    _, tv, _ = top
    if depth > 11.0:
        return None

    half_w = max(4.0, (radius / depth) * focal_px)
    x1 = max(0.0, bu - half_w)
    x2 = min(float(width - 1), bu + half_w)
    y1 = max(0.0, float(tv))
    y2 = min(float(height_px - 1), float(bv))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 10 or bh < 14:
        return None
    return (
        ((x1 + x2) * 0.5) / width,
        ((y1 + y2) * 0.5) / height_px,
        bw / width,
        bh / height_px,
    )


def export_yolo_dataset(
    out_dir: str | Path = "data/drone_yolo_dataset",
    num_images: int = 800,
    val_ratio: float = 0.2,
    seed: int = 42,
    create_zip: bool = True,
    randomize: bool = True,
) -> Path:
    rng = random.Random(seed)
    root = Path(out_dir)
    if root.exists():
        shutil.rmtree(root)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    width, height_px = 640, 480
    n_val = int(num_images * val_ratio)

    for idx in range(num_images):
        split = "val" if idx < n_val else "train"
        world = SimWorld(arena_half_size=6.5, num_obstacles=rng.randint(5, 13), seed=seed + idx)

        # Pick drone pose clear of obstacles so camera is never buried inside a wall/tree
        drone_x, drone_y = 0.0, 0.0
        for _ in range(25):
            cx_d = rng.uniform(-3.5, 3.5)
            cy_d = rng.uniform(-3.5, 3.5)
            if all(math.hypot(cx_d - o.x, cy_d - o.y) > (o.radius + 1.1) for o in world.obstacles):
                drone_x, drone_y = cx_d, cy_d
                break
        drone_z = rng.uniform(0.8, 3.0)
        drone_yaw = rng.uniform(0.0, 360.0)

        p_dist = rng.uniform(1.6, 8.2)
        p_angle = math.radians(drone_yaw + rng.uniform(-25.0, 25.0))
        world.person.x = drone_x + math.cos(p_angle) * p_dist
        world.person.y = drone_y + math.sin(p_angle) * p_dist
        world.person.height = rng.uniform(1.55, 1.90) if randomize else 1.72
        world.person.walk_phase = rng.uniform(0.0, 6.28)

        fpv = world.render_drone_fpv(
            drone_x,
            drone_y,
            drone_z,
            drone_yaw,
            width=width,
            height=height_px,
            randomize_rng=rng if randomize else None,
        )
        if randomize:
            fpv = _apply_camera_domain_randomization(fpv, rng)
        labels: list[str] = []

        p_box = _project_bbox_3d(
            world,
            world.person.x,
            world.person.y,
            radius=0.34,
            height=world.person.height,
            drone_x=drone_x,
            drone_y=drone_y,
            drone_z=drone_z,
            drone_yaw_deg=drone_yaw,
            width=width,
            height_px=height_px,
        )
        if p_box is not None:
            labels.append(f"0 {p_box[0]:.6f} {p_box[1]:.6f} {p_box[2]:.6f} {p_box[3]:.6f}")

        for obs in world.obstacles:
            o_box = _project_bbox_3d(
                world,
                obs.x,
                obs.y,
                radius=obs.radius,
                height=obs.height,
                drone_x=drone_x,
                drone_y=drone_y,
                drone_z=drone_z,
                drone_yaw_deg=drone_yaw,
                width=width,
                height_px=height_px,
            )
            if o_box is not None:
                labels.append(f"1 {o_box[0]:.6f} {o_box[1]:.6f} {o_box[2]:.6f} {o_box[3]:.6f}")

        stem = f"fpv_{idx:04d}"
        cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), fpv)
        (root / "labels" / split / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")

    data_yaml = (
        f"path: /content/drone_yolo_dataset\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: person\n"
        f"  1: obstacle\n"
    )
    (root / "data.yaml").write_text(data_yaml, encoding="utf-8")

    if create_zip:
        zip_path = root.parent / f"{root.name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in root.rglob("*"):
                if file.is_file():
                    zf.write(file, arcname=str(Path(root.name) / file.relative_to(root)))
        return zip_path
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Drone FPV YOLO dataset for Colab training")
    parser.add_argument("--num-images", type=int, default=800)
    parser.add_argument("--out-dir", default="data/drone_yolo_dataset")
    parser.add_argument("--no-randomize", action="store_true", help="Disable domain randomization")
    args = parser.parse_args()
    out = export_yolo_dataset(
        out_dir=args.out_dir,
        num_images=args.num_images,
        create_zip=True,
        randomize=not args.no_randomize,
    )
    print(f"Exported YOLO dataset: {out}")
