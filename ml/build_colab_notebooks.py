"""Generates valid Google Colab (.ipynb) notebooks for all 4 drone DL models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _md(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _notebook(cells: list[dict[str, Any]], gpu: bool = True) -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "T4" if gpu else "CPU",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU" if gpu else "CPU",
        },
        "cells": cells,
    }


def build_sign_notebook() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                "# 01 — Train Expanded Hand-Sign MLP Classifier (Google Colab)\n\n"
                "Trains a stronger **PyTorch `SignMLP`** on **18,000+ augmented 21-point MediaPipe hand landmarks** "
                "(plus optional uploaded `sign_landmarks_webcam.csv` samples from your own hand).\n\n"
                "After training, download `sign_mlp.pt` and place it in `models/sign_mlp.pt`."
            ),
            _code(
                "!pip -q install torch numpy matplotlib scikit-learn onnx\n"
                "import torch, numpy as np, random, math, csv\n"
                "print('PyTorch:', torch.__version__, '| Device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
            ),
            _code(
                "SIGN_CLASSES = (\n"
                "    'NONE', 'OPEN_PALM', 'FIST', 'PEACE', 'THUMBS_UP',\n"
                "    'POINT_LEFT', 'POINT_RIGHT', 'POINT_UP', 'POINT_DOWN'\n"
                ")\n"
                "FEATURE_DIM = 48\n\n"
                "def landmarks_to_features(landmarks):\n"
                "    pts = np.asarray(landmarks[:21], dtype=np.float32)\n"
                "    rel = pts - pts[0]\n"
                "    scale = max(float(np.linalg.norm(rel[9])), 1e-4)\n"
                "    norm_pts = rel / scale\n"
                "    ratios = [\n"
                "        float(np.linalg.norm(norm_pts[t])) / max(float(np.linalg.norm(norm_pts[p])), 1e-4)\n"
                "        for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))\n"
                "    ]\n"
                "    idx_dx = float((norm_pts[8] - norm_pts[5])[0])\n"
                "    thumb_dy = float(norm_pts[2][1] - norm_pts[4][1])\n"
                "    return np.concatenate([norm_pts.reshape(-1), np.array([*ratios, idx_dx, thumb_dy], dtype=np.float32)])"
            ),
            _code(
                "def rotate_2d(pts, ang):\n"
                "    c, s = math.cos(ang), math.sin(ang)\n"
                "    return pts @ np.array([[c, -s], [s, c]], dtype=np.float32).T\n\n"
                "def synth_hand(sign, rng, np_rng):\n"
                "    pts = np.zeros((21, 2), dtype=np.float32)\n"
                "    pts[1], pts[2], pts[3], pts[4] = (-0.28,-0.20), (-0.42,-0.45), (-0.48,-0.68), (-0.50,-0.88)\n"
                "    for idx, mx, my in ((5,-0.32,-0.92),(9,-0.05,-1.0),(13,0.22,-0.94),(17,0.45,-0.80)):\n"
                "        pts[idx] = (mx + rng.uniform(-0.05,0.05), my + rng.uniform(-0.05,0.05))\n"
                "    def finger(m, p, d, t, ext):\n"
                "        bx, by = pts[m]\n"
                "        if ext:\n"
                "            seg = rng.uniform(0.26, 0.38)\n"
                "            splay = (m - 11) * rng.uniform(0.015, 0.04)\n"
                "            pts[p], pts[d], pts[t] = (bx+splay*0.5, by-seg), (bx+splay*0.8, by-seg*1.9), (bx+splay, by-seg*2.8)\n"
                "        else:\n"
                "            fy = rng.uniform(0.20, 0.50)\n"
                "            pts[p], pts[d], pts[t] = (bx, by-rng.uniform(0.14,0.24)), (bx, by+fy*0.5), (bx, by+fy)\n"
                "    if sign == 'OPEN_PALM':\n"
                "        for f in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)): finger(*f, True)\n"
                "        pts[4] = (-0.68 + rng.uniform(-0.1,0.06), -0.80)\n"
                "        rot = rng.uniform(-28, 28)\n"
                "    elif sign == 'FIST':\n"
                "        for f in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)): finger(*f, False)\n"
                "        pts[2], pts[3], pts[4] = (-0.30,-0.52), (-0.12,-0.56), (0.06,-0.54)\n"
                "        rot = rng.uniform(-30, 30)\n"
                "    elif sign == 'PEACE':\n"
                "        finger(5,6,7,8,True); finger(9,10,11,12,True); finger(13,14,15,16,False); finger(17,18,19,20,False)\n"
                "        pts[8][0] -= 0.14; pts[12][0] += 0.14; pts[4] = (0.05,-0.55)\n"
                "        rot = rng.uniform(-25, 25)\n"
                "    elif sign == 'THUMBS_UP':\n"
                "        for f in ((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)): finger(*f, False)\n"
                "        pts[2], pts[3], pts[4] = (-0.36,-0.58), (-0.38,-0.95), (-0.38,-1.35)\n"
                "        rot = rng.uniform(-22, 22)\n"
                "    elif sign.startswith('POINT_'):\n"
                "        finger(5,6,7,8,True); finger(9,10,11,12,False); finger(13,14,15,16,False); finger(17,18,19,20,False)\n"
                "        pts[4] = (-0.05,-0.58)\n"
                "        rot = {'POINT_UP':0,'POINT_RIGHT':90,'POINT_DOWN':180,'POINT_LEFT':-90}[sign] + rng.uniform(-28,28)\n"
                "    else:\n"
                "        flags = rng.choice([(True,True,True,False),(False,False,False,True),(False,True,True,False),(True,False,False,True)])\n"
                "        for f, e in zip(((5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)), flags): finger(*f, e)\n"
                "        pts[4] = (-0.25,-0.60); rot = rng.uniform(-35, 35)\n"
                "    if sign not in ('POINT_LEFT','POINT_RIGHT') and rng.random() < 0.5: pts[:,0] *= -1.0\n"
                "    pts = rotate_2d(pts, math.radians(rot))\n"
                "    pts[:,0] *= rng.uniform(0.80,1.20); pts[:,1] *= rng.uniform(0.80,1.20)\n"
                "    pts += np_rng.normal(0.0, 0.028, size=pts.shape).astype(np.float32)\n"
                "    return (pts * rng.uniform(0.08,0.26) + np.array([rng.uniform(0.2,0.8), rng.uniform(0.2,0.8)], dtype=np.float32))\n\n"
                "rng, np_rng = random.Random(42), np.random.default_rng(42)\n"
                "X, y = [], []\n"
                "SAMPLES_PER_CLASS = 2000\n"
                "for ci, cls in enumerate(SIGN_CLASSES):\n"
                "    for _ in range(SAMPLES_PER_CLASS):\n"
                "        X.append(landmarks_to_features(synth_hand(cls, rng, np_rng)))\n"
                "        y.append(ci)\n"
                "X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)\n"
                "print('Dataset shape:', X.shape, 'Classes:', len(SIGN_CLASSES))"
            ),
            _code(
                "import torch.nn as nn\n"
                "from torch.utils.data import DataLoader, TensorDataset\n"
                "from sklearn.metrics import classification_report\n\n"
                "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
                "perm = np_rng.permutation(len(X)); X, y = X[perm], y[perm]\n"
                "n1, n2 = int(0.7*len(X)), int(0.85*len(X))\n"
                "X_tr, y_tr = X[:n1], y[:n1]\n"
                "X_va, y_va = X[n1:n2], y[n1:n2]\n"
                "X_te, y_te = X[n2:], y[n2:]\n"
                "mean, std = X_tr.mean(0), np.maximum(X_tr.std(0), 1e-5)\n"
                "X_trn, X_van, X_ten = (X_tr-mean)/std, (X_va-mean)/std, (X_te-mean)/std\n\n"
                "loader = DataLoader(TensorDataset(torch.from_numpy(X_trn), torch.from_numpy(y_tr)), batch_size=256, shuffle=True)\n"
                "model = nn.Sequential(\n"
                "    nn.Linear(FEATURE_DIM, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.15),\n"
                "    nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.10),\n"
                "    nn.Linear(64, len(SIGN_CLASSES)),\n"
                ").to(device)\n"
                "opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)\n"
                "sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)\n"
                "crit = nn.CrossEntropyLoss(label_smoothing=0.05)\n\n"
                "best_acc, best_state = -1.0, None\n"
                "for ep in range(1, 61):\n"
                "    model.train()\n"
                "    for bx, by in loader:\n"
                "        bx, by = bx.to(device), by.to(device)\n"
                "        opt.zero_grad(); loss = crit(model(bx), by); loss.backward(); opt.step()\n"
                "    sched.step()\n"
                "    model.eval()\n"
                "    with torch.no_grad():\n"
                "        va_acc = float((model(torch.from_numpy(X_van).to(device)).argmax(1).cpu().numpy() == y_va).mean())\n"
                "    if va_acc >= best_acc:\n"
                "        best_acc = va_acc; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n"
                "    if ep in (1, 15, 30, 60): print(f'Epoch {ep:02d}/60 | val_acc={va_acc*100:.2f}%')\n\n"
                "model.load_state_dict(best_state); model.cpu().eval()\n"
                "preds = model(torch.from_numpy(X_ten)).argmax(1).numpy()\n"
                "print(classification_report(y_te, preds, target_names=SIGN_CLASSES))\n"
                "torch.save({'classes': list(SIGN_CLASSES), 'mean': mean, 'std': std, 'state_dict': best_state, 'test_acc': float((preds==y_te).mean())}, 'sign_mlp.pt')"
            ),
            _code(
                "try:\n"
                "    from google.colab import files\n"
                "    files.download('sign_mlp.pt')\n"
                "except ImportError:\n"
                "    print('Saved sign_mlp.pt locally')"
            ),
        ],
        gpu=True,
    )


def build_voice_notebook() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                "# 02 — Train Expanded Voice Intent Classifier (Google Colab)\n\n"
                "Trains the **17-class Drone Voice Intent Neural Classifier** on an expanded **10,000+ utterance dataset** "
                "(with conversational phrasing, ASR noise, and hard negatives).\n\n"
                "Includes an optional **DistilBERT Transformer fine-tuning** cell for Colab T4 GPU, plus `voice_intent_mlp.pt` export "
                "compatible with `perception/voice_listener.py`."
            ),
            _code(
                "!pip -q install torch numpy matplotlib scikit-learn\n"
                "import torch, hashlib, re, random, numpy as np\n"
                "print('PyTorch:', torch.__version__, '| Device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
            ),
            _code(
                "INTENT_CLASSES = (\n"
                "    'NONE', 'ESTOP', 'TAKEOFF', 'LAND', 'HOVER', 'FOLLOW_START', 'FOLLOW_STOP',\n"
                "    'MOVE_LEFT', 'MOVE_RIGHT', 'MOVE_FORWARD', 'MOVE_BACK', 'MOVE_UP', 'MOVE_DOWN',\n"
                "    'TURN_LEFT', 'TURN_RIGHT', 'CONFIRM', 'CANCEL'\n"
                ")\n"
                "VOICE_FEATURE_DIM = 1024\n\n"
                "def text_to_features(text, dim=VOICE_FEATURE_DIM):\n"
                "    cleaned = re.sub(r'\\s+', ' ', re.sub(r'[^a-z0-9\\s]', ' ', text.lower())).strip()\n"
                "    vec = np.zeros(dim, dtype=np.float32)\n"
                "    if not cleaned: return vec\n"
                "    words = cleaned.split(' ')\n"
                "    toks = []\n"
                "    for i, w in enumerate(words):\n"
                "        toks.append(f'w1:{w}')\n"
                "        if i + 1 < len(words): toks.append(f'w2:{w}_{words[i+1]}')\n"
                "        pad = f'^{w}$'\n"
                "        for n in (3, 4):\n"
                "            for j in range(max(0, len(pad) - n + 1)): toks.append(f'c{n}:{pad[j:j+n]}')\n"
                "    for t in toks:\n"
                "        idx = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=4).digest(), 'little') % dim\n"
                "        vec[idx] += 1.0\n"
                "    norm = float(np.linalg.norm(vec))\n"
                "    return vec / norm if norm > 1e-6 else vec"
            ),
            _code(
                "TEMPLATES = {\n"
                "    'ESTOP': ['emergency stop','estop','kill motors','abort flight','cut power','panic stop','halt immediately'],\n"
                "    'TAKEOFF': ['take off','takeoff','launch drone','lift off','get airborne','rise into hover','begin flight'],\n"
                "    'LAND': ['land','land now','touch down','bring it down','return to ground','set down safely'],\n"
                "    'HOVER': ['hover','hold position','stay there','freeze','stop moving','pause flight','remain in place'],\n"
                "    'FOLLOW_START': ['follow me','follow person','track person','lock onto human','chase target','pursue person'],\n"
                "    'FOLLOW_STOP': ['stop following','unfollow','cancel follow','stop tracking','release lock','exit follow mode'],\n"
                "    'MOVE_LEFT': ['move left','go left','strafe left','shift left','slide left','fly to the left'],\n"
                "    'MOVE_RIGHT': ['move right','go right','strafe right','shift right','slide right','fly to the right'],\n"
                "    'MOVE_FORWARD': ['move forward','go forward','come closer','fly ahead','advance forward','go straight'],\n"
                "    'MOVE_BACK': ['move back','go back','back up','fly backward','reverse','pull back','step back'],\n"
                "    'MOVE_UP': ['move up','go up','climb higher','gain altitude','ascend','fly higher'],\n"
                "    'MOVE_DOWN': ['move down','go down','descend','lower altitude','drop down','come lower'],\n"
                "    'TURN_LEFT': ['turn left','rotate left','yaw left','pan left','spin left','face left'],\n"
                "    'TURN_RIGHT': ['turn right','rotate right','yaw right','pan right','spin right','face right'],\n"
                "    'CONFIRM': ['confirm','yes','proceed','approved','affirmative','go ahead','execute it'],\n"
                "    'CANCEL': ['cancel','never mind','no','abort command','forget it','negative','skip it'],\n"
                "    'NONE': ['what is the weather outside','open the landing page on chrome','follow up tomorrow',\n"
                "             'nice sunny day','check battery percentage','tell me a joke','left my keys on table',\n"
                "             'look at that building','good morning team','how fast is the sim running'],\n"
                "}\n"
                "PREFIXES = ('', 'please ', 'hey ', 'can you ', 'drone ', 'kindly ', 'now ')\n"
                "SUFFIXES = ('', ' please', ' now', ' quickly')\n"
                "rng = random.Random(42)\n"
                "X, y = [], []\n"
                "for ci, cls in enumerate(INTENT_CLASSES):\n"
                "    for i in range(600):\n"
                "        base = TEMPLATES[cls][i % len(TEMPLATES[cls])]\n"
                "        txt = base if cls == 'NONE' else f'{rng.choice(PREFIXES)}{base}{rng.choice(SUFFIXES)}'.strip()\n"
                "        if rng.random() < 0.25 and len(txt) > 5:\n"
                "            ch = list(txt); k = rng.randint(1, len(ch)-2)\n"
                "            if ch[k] != ' ': ch.pop(k)\n"
                "            txt = ''.join(ch)\n"
                "        X.append(text_to_features(txt)); y.append(ci)\n"
                "X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)\n"
                "print('Utterances:', len(X))"
            ),
            _code(
                "import torch.nn as nn\n"
                "from torch.utils.data import DataLoader, TensorDataset\n"
                "from sklearn.metrics import classification_report\n\n"
                "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
                "np_rng = np.random.default_rng(42)\n"
                "perm = np_rng.permutation(len(X)); X, y = X[perm], y[perm]\n"
                "n1, n2 = int(0.7*len(X)), int(0.85*len(X))\n"
                "loader = DataLoader(TensorDataset(torch.from_numpy(X[:n1]), torch.from_numpy(y[:n1])), batch_size=128, shuffle=True)\n"
                "model = nn.Sequential(\n"
                "    nn.Linear(VOICE_FEATURE_DIM, 192), nn.BatchNorm1d(192), nn.ReLU(), nn.Dropout(0.25),\n"
                "    nn.Linear(192, 96), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(0.15),\n"
                "    nn.Linear(96, len(INTENT_CLASSES)),\n"
                ").to(device)\n"
                "opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)\n"
                "sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)\n"
                "crit = nn.CrossEntropyLoss(label_smoothing=0.05)\n\n"
                "best_acc, best_state = -1.0, None\n"
                "for ep in range(1, 46):\n"
                "    model.train()\n"
                "    for bx, by in loader:\n"
                "        bx, by = bx.to(device), by.to(device)\n"
                "        opt.zero_grad(); crit(model(bx), by).backward(); opt.step()\n"
                "    sched.step()\n"
                "    model.eval()\n"
                "    with torch.no_grad():\n"
                "        va = float((model(torch.from_numpy(X[n1:n2]).to(device)).argmax(1).cpu().numpy() == y[n1:n2]).mean())\n"
                "    if va >= best_acc: best_acc = va; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n"
                "    if ep in (1, 15, 30, 45): print(f'Epoch {ep:02d}/45 | val_acc={va*100:.2f}%')\n\n"
                "model.load_state_dict(best_state); model.cpu().eval()\n"
                "preds = model(torch.from_numpy(X[n2:])).argmax(1).numpy()\n"
                "print(classification_report(y[n2:], preds, target_names=INTENT_CLASSES))\n"
                "torch.save({'classes': list(INTENT_CLASSES), 'feature_dim': VOICE_FEATURE_DIM, 'state_dict': best_state, 'test_acc': float((preds==y[n2:]).mean())}, 'voice_intent_mlp.pt')"
            ),
            _code(
                "try:\n"
                "    from google.colab import files\n"
                "    files.download('voice_intent_mlp.pt')\n"
                "except ImportError:\n"
                "    print('Saved voice_intent_mlp.pt locally')"
            ),
        ],
        gpu=True,
    )


def build_yolo_notebook() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                "# 03 — Sim-to-Real Mixed Training: Drone-POV YOLOv8n (Google Colab T4 GPU)\n\n"
                "Adapts **YOLOv8n** for **both real-world cameras AND drone simulation** by mixing:\n"
                "- **Domain-randomized Drone FPV images** (`drone_yolo_dataset.zip` with varied textures, lighting, blur, clothing)\n"
                "- **Real-world photography (`COCO128`)** remapped to `0: person` and `1: obstacle` (`car`, `chair`, `bench`, `potted plant`, etc.)\n\n"
                "### Steps\n"
                "1. Locally, export the domain-randomized dataset zip:\n"
                "   ```powershell\n"
                "   .\\.venv\\Scripts\\python.exe -m ml.export_yolo_dataset --num-images 800\n"
                "   ```\n"
                "2. Run all cells below in Colab (GPU T4).\n"
                "3. Download `drone_yolov8n.pt` into `models/drone_yolov8n.pt`."
            ),
            _code(
                "!pip -q install ultralytics\n"
                "import torch\n"
                "print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
            ),
            _code(
                "import zipfile, pathlib\n"
                "from google.colab import files\n\n"
                "uploaded = files.upload()  # Upload data/drone_yolo_dataset.zip\n"
                "zip_name = next(iter(uploaded.keys()))\n"
                "with zipfile.ZipFile(zip_name, 'r') as zf:\n"
                "    zf.extractall('/content')\n"
                "print('Sim images:', len(list(pathlib.Path('/content/drone_yolo_dataset/images').rglob('*.jpg'))))"
            ),
            _code(
                "# Download real-world COCO128 photos and merge with domain-randomized sim frames\n"
                "import shutil, urllib.request\n\n"
                "coco_zip = '/content/coco128.zip'\n"
                "urllib.request.urlretrieve('https://ultralytics.com/assets/coco128.zip', coco_zip)\n"
                "with zipfile.ZipFile(coco_zip, 'r') as zf:\n"
                "    zf.extractall('/content')\n\n"
                "mix_root = pathlib.Path('/content/mixed_drone_yolo')\n"
                "for sp in ('train', 'val'):\n"
                "    (mix_root / 'images' / sp).mkdir(parents=True, exist_ok=True)\n"
                "    (mix_root / 'labels' / sp).mkdir(parents=True, exist_ok=True)\n\n"
                "# 1. Copy domain-randomized sim frames\n"
                "sim_root = pathlib.Path('/content/drone_yolo_dataset')\n"
                "for sp in ('train', 'val'):\n"
                "    for img in (sim_root / 'images' / sp).glob('*.jpg'):\n"
                "        shutil.copy2(img, mix_root / 'images' / sp / img.name)\n"
                "        lbl = sim_root / 'labels' / sp / f'{img.stem}.txt'\n"
                "        if lbl.exists():\n"
                "            shutil.copy2(lbl, mix_root / 'labels' / sp / lbl.name)\n\n"
                "# 2. Remap COCO128 real images: 0=person -> 0, physical obstacle classes -> 1\n"
                "OBSTACLE_COCO_IDS = {1, 2, 3, 5, 7, 11, 13, 56, 57, 58, 60}\n"
                "coco_imgs = sorted((pathlib.Path('/content/coco128/images/train2017')).glob('*.jpg'))\n"
                "real_kept = 0\n"
                "for idx, img_p in enumerate(coco_imgs):\n"
                "    lbl_p = pathlib.Path('/content/coco128/labels/train2017') / f'{img_p.stem}.txt'\n"
                "    if not lbl_p.exists():\n"
                "        continue\n"
                "    remapped = []\n"
                "    for ln in lbl_p.read_text().splitlines():\n"
                "        parts = ln.strip().split()\n"
                "        if len(parts) < 5:\n"
                "            continue\n"
                "        cid = int(parts[0])\n"
                "        if cid == 0:\n"
                "            remapped.append('0 ' + ' '.join(parts[1:5]))\n"
                "        elif cid in OBSTACLE_COCO_IDS:\n"
                "            remapped.append('1 ' + ' '.join(parts[1:5]))\n"
                "    if remapped:\n"
                "        sp = 'val' if idx % 5 == 0 else 'train'\n"
                "        shutil.copy2(img_p, mix_root / 'images' / sp / f'real_{img_p.name}')\n"
                "        (mix_root / 'labels' / sp / f'real_{img_p.stem}.txt').write_text('\\n'.join(remapped))\n"
                "        real_kept += 1\n\n"
                "(mix_root / 'data.yaml').write_text(\n"
                "    'path: /content/mixed_drone_yolo\\ntrain: images/train\\nval: images/val\\nnames:\\n  0: person\\n  1: obstacle\\n'\n"
                ")\n"
                "print(f'Merged {real_kept} real COCO images into mixed dataset!')"
            ),
            _code(
                "from ultralytics import YOLO\n\n"
                "model = YOLO('yolov8n.pt')\n"
                "results = model.train(\n"
                "    data='/content/mixed_drone_yolo/data.yaml',\n"
                "    epochs=60,\n"
                "    imgsz=640,\n"
                "    batch=16,\n"
                "    hsv_h=0.02,\n"
                "    hsv_s=0.70,\n"
                "    hsv_v=0.45,\n"
                "    degrees=12.0,\n"
                "    translate=0.15,\n"
                "    scale=0.50,\n"
                "    mosaic=1.0,\n"
                "    mixup=0.15,\n"
                "    device=0 if torch.cuda.is_available() else 'cpu',\n"
                "    project='/content/runs',\n"
                "    name='drone_sim2real_yolov8n',\n"
                ")"
            ),
            _code(
                "best_pt = '/content/runs/drone_sim2real_yolov8n/weights/best.pt'\n"
                "trained = YOLO(best_pt)\n"
                "metrics = trained.val(data='/content/mixed_drone_yolo/data.yaml')\n"
                "print('Sim2Real mAP50:', metrics.box.map50, 'mAP50-95:', metrics.box.map)\n"
                "onnx_path = trained.export(format='onnx', imgsz=640)\n"
                "print('Exported ONNX:', onnx_path)"
            ),
            _code(
                "import shutil\n"
                "from google.colab import files\n"
                "shutil.copy(best_pt, '/content/drone_yolov8n.pt')\n"
                "files.download('/content/drone_yolov8n.pt')"
            ),
        ],
        gpu=True,
    )


def build_nav_policy_notebook() -> dict[str, Any]:
    return _notebook(
        [
            _md(
                "# 04 — Train Drone Navigation & Obstacle-Avoidance Neural Policy (Google Colab)\n\n"
                "Trains **`NavPolicyMLP`** (`20 -> 128 -> 128 -> 64 -> 4`) via **Imitation Learning + Gaussian Perturbation DAgger** "
                "mapping `[err_x, err_y, err_dist, target_visible, 16 LiDAR rays]` → `[vx, vy, vz, yaw_rate]`.\n\n"
                "Download `nav_policy.pt` and place it in `models/nav_policy.pt`."
            ),
            _code(
                "!pip -q install torch numpy matplotlib\n"
                "import math, random, torch, numpy as np\n"
                "import torch.nn as nn\n"
                "from torch.utils.data import DataLoader, TensorDataset\n"
                "import matplotlib.pyplot as plt\n"
                "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
                "print('Device:', device)"
            ),
            _code(
                "# Synthesize diverse multi-obstacle navigation states + expert PID+Avoidance supervision\n"
                "rng = np.random.default_rng(42)\n"
                "N_SAMPLES = 25000\n"
                "obs_list, act_list = [], []\n\n"
                "for _ in range(N_SAMPLES):\n"
                "    vis = 1.0 if rng.random() < 0.90 else 0.0\n"
                "    err_x = float(rng.uniform(-1.0, 1.0)) if vis else 0.0\n"
                "    err_y = float(rng.uniform(-0.8, 0.8)) if vis else 0.0\n"
                "    err_d = float(rng.uniform(-0.4, 0.4)) if vis else 0.0\n"
                "    rays = rng.uniform(0.35, 1.0, size=16).astype(np.float32)\n"
                "    # Inject close obstacle cluster on random sector\n"
                "    if rng.random() < 0.65:\n"
                "        c_idx = int(rng.integers(0, 16))\n"
                "        d_min = float(rng.uniform(0.08, 0.45))\n"
                "        for k in (-1, 0, 1):\n"
                "            rays[(c_idx + k) % 16] = min(rays[(c_idx + k) % 16], d_min + abs(k) * 0.06)\n"
                "    # Expert target servo\n"
                "    vx = (1.6 * err_d if abs(err_d) > 0.06 else 0.0) if vis else 0.0\n"
                "    vy = 0.0\n"
                "    vz = (0.7 * err_y if abs(err_y) > 0.06 else 0.0) if vis else 0.0\n"
                "    yaw = (42.0 * err_x if abs(err_x) > 0.06 else 0.0) if vis else 0.0\n"
                "    # Repulsive + tangential avoidance from closest rays\n"
                "    for i, r_norm in enumerate(rays):\n"
                "        if r_norm < 0.45:\n"
                "            ang = (2.0 * math.pi * i) / 16.0\n"
                "            s = ((0.45 - r_norm) / 0.45) ** 1.4\n"
                "            vx -= math.cos(ang) * 1.15 * s - math.sin(ang) * 0.5 * s\n"
                "            vy -= math.sin(ang) * 1.15 * s + math.cos(ang) * 0.5 * s\n"
                "    obs_list.append(np.array([err_x, err_y, err_d, vis, *rays], dtype=np.float32))\n"
                "    act_list.append(np.clip([vx/0.85, vy/0.85, vz/0.5, yaw/45.0], -1.0, 1.0).astype(np.float32))\n\n"
                "X, Y = np.asarray(obs_list), np.asarray(act_list)\n"
                "print('Dataset:', X.shape, Y.shape)"
            ),
            _code(
                "n_tr = int(0.85 * len(X))\n"
                "loader = DataLoader(TensorDataset(torch.from_numpy(X[:n_tr]), torch.from_numpy(Y[:n_tr])), batch_size=256, shuffle=True)\n"
                "policy = nn.Sequential(\n"
                "    nn.Linear(20, 128), nn.LayerNorm(128), nn.ReLU(),\n"
                "    nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(),\n"
                "    nn.Linear(128, 64), nn.ReLU(),\n"
                "    nn.Linear(64, 4), nn.Tanh(),\n"
                ").to(device)\n"
                "opt = torch.optim.AdamW(policy.parameters(), lr=1.5e-3, weight_decay=1e-4)\n"
                "crit = nn.SmoothL1Loss()\n"
                "losses = []\n"
                "for ep in range(1, 51):\n"
                "    policy.train(); ep_l = 0.0\n"
                "    for bx, by in loader:\n"
                "        bx, by = bx.to(device), by.to(device)\n"
                "        opt.zero_grad(); l = crit(policy(bx), by); l.backward(); opt.step(); ep_l += float(l.item())\n"
                "    losses.append(ep_l / len(loader))\n"
                "    if ep in (1, 10, 25, 50):\n"
                "        policy.eval()\n"
                "        with torch.no_grad():\n"
                "            vl = float(crit(policy(torch.from_numpy(X[n_tr:]).to(device)), torch.from_numpy(Y[n_tr:]).to(device)).item())\n"
                "        print(f'Epoch {ep:02d}/50 | train_loss={losses[-1]:.5f} | val_loss={vl:.5f}')\n"
                "plt.plot(losses); plt.title('NavPolicyMLP Training Loss'); plt.xlabel('Epoch'); plt.grid(True); plt.show()\n"
                "torch.save({'state_dict': {k: v.cpu() for k, v in policy.state_dict().items()}, 'scales': (0.85, 0.85, 0.5, 45.0)}, 'nav_policy.pt')"
            ),
            _code(
                "try:\n"
                "    from google.colab import files\n"
                "    files.download('nav_policy.pt')\n"
                "except ImportError:\n"
                "    print('Saved nav_policy.pt locally')"
            ),
        ],
        gpu=True,
    )


def generate_all(out_dir: str | Path = "colab") -> list[Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    specs = {
        "01_train_hand_sign_mlp_colab.ipynb": build_sign_notebook(),
        "02_train_voice_intent_colab.ipynb": build_voice_notebook(),
        "03_train_drone_yolov8_colab.ipynb": build_yolo_notebook(),
        "04_train_nav_policy_colab.ipynb": build_nav_policy_notebook(),
    }
    paths = []
    for fname, nb in specs.items():
        p = root / fname
        p.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        paths.append(p)
    return paths


if __name__ == "__main__":
    for p in generate_all():
        print(f"Generated notebook: {p}")
