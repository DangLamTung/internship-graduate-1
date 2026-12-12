#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPIDER level-wise training (1 fold) - fixes the coarse patient->slice label assignment.

Mỗi mẫu = MỘT TẦNG ĐĨA (crop quanh đĩa, gồm 2 thân đốt kề + ống sống), nhãn lấy từ đúng
dòng `radiological_gradings.csv` của tầng đó. Dự đoán bệnh nhân = max qua các tầng.

Split giữ nguyên như pipeline R1 (151 train / 22 val / 43 test, seed 42) để so sánh trực tiếp.
"""
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

IS_KAGGLE = os.path.exists("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
WORK_DIR = "/kaggle/working" if IS_KAGGLE else os.path.abspath("./kaggle_kernel/out_level")
DATA_DIR = "/tmp/spider" if IS_KAGGLE else os.path.abspath("./data/spider")
os.makedirs(WORK_DIR, exist_ok=True)

print(f"[INFO] Kaggle={IS_KAGGLE} work={WORK_DIR} data={DATA_DIR}")
if IS_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "huggingface_hub", "SimpleITK", "timm",
                    "scikit-learn", "pandas"], check=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (auc, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

SEED = 42


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


seed_everything(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device={device}")


@dataclass
class Config:
    classes: Tuple[str, ...] = (
        "disc_herniation", "disc_degeneration", "disc_narrowing", "spondylolisthesis",
        "modic_changes", "disc_bulging", "endplate_irregularity",
    )
    num_classes: int = 7
    image_size: int = 224
    backbone_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    embed_dim: int = 512
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    batch_size: int = 32
    accum_steps: int = 2
    lr_vit: float = 2e-5
    lr_cls: float = 2e-4
    weight_decay: float = 2e-2
    epochs: int = 10
    patience: int = 3
    asl_gamma_neg: float = 3.0
    asl_gamma_pos: float = 1.0
    asl_margin: float = 0.05
    rarity_power: float = 0.35
    crop_si_factor: float = 3.2      # chiều cao crop = 3.2 x chiều cao đĩa
    crop_ap_factor: float = 2.4      # chiều rộng crop = 2.4 x chiều rộng đĩa
    crop_min_si: int = 128
    crop_min_ap: int = 120
    slices_per_level: int = 1        # số crop / tầng / series (mỗi crop là 2.5D 3 lát)


cfg = Config()


# --------------------------------------------------------------------------------------
# Data download
# --------------------------------------------------------------------------------------
ZENODO = {
    "radiological_gradings.csv": "https://zenodo.org/api/records/10159290/files/radiological_gradings.csv/content",
    "overview.csv": "https://zenodo.org/api/records/10159290/files/overview.csv/content",
    "images.zip": "https://zenodo.org/api/records/10159290/files/images.zip/content",
    "masks.zip": "https://zenodo.org/api/records/10159290/files/masks.zip/content",
}


def prepare_data(dest: str) -> str:
    os.makedirs(dest, exist_ok=True)
    has_aria = shutil.which("aria2c")
    if not has_aria and IS_KAGGLE:
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=False)
        has_aria = shutil.which("aria2c")
    for fname, url in ZENODO.items():
        fp = os.path.join(dest, fname)
        if os.path.exists(fp) and os.path.getsize(fp) > 0:
            print(f"  [FOUND] {fname}")
            continue
        if has_aria:
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--file-allocation=none",
                            "--summary-interval=10", "-d", dest, "-o", fname, url], check=False)
        else:
            subprocess.run(["curl", "-f", "-L", "--retry", "3", "-C", "-", "-o", fp, url], check=False)
    for zname, inner in (("images.zip", "images"), ("masks.zip", "masks")):
        zp = os.path.join(dest, zname)
        od = os.path.join(dest, inner)
        if os.path.exists(zp) and (not os.path.isdir(od) or not os.listdir(od)):
            print(f"[DATA] extracting {zname}")
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(dest)
    return dest


# --------------------------------------------------------------------------------------
# Patient split (identical to the previous runs)
# --------------------------------------------------------------------------------------
def multilabel_stratified_patient_split(records, ratios=(0.80, 0.20), seed=42):
    pat_to_labels = {}
    for r in records:
        pat_to_labels.setdefault(r["patient_id"], r["labels"])
    pats = sorted(pat_to_labels)
    rng = np.random.RandomState(seed)
    rng.shuffle(pats)
    Y = np.array([pat_to_labels[p] for p in pats], dtype=np.float32)
    N, K = Y.shape
    ns = len(ratios)
    total_pos, target_pos = Y.sum(0), np.outer(ratios, Y.sum(0))
    target_pats = np.array([int(round(r * N)) for r in ratios])
    split_pats = [[] for _ in range(ns)]
    curr_pos = np.zeros((ns, K), dtype=np.float32)
    curr_pats = np.zeros(ns, dtype=int)
    unassigned = set(range(N))
    while unassigned:
        ul = list(unassigned)
        us = Y[ul].sum(0)
        if us.max() == 0:
            for idx in ul:
                b = int(np.argmax([(target_pats[s] - curr_pats[s]) / (target_pats[s] + 1e-6) for s in range(ns)]))
                split_pats[b].append(pats[idx]); curr_pats[b] += 1
            break
        pos_classes = [c for c in range(K) if us[c] > 0]
        rare = min(pos_classes, key=lambda c: us[c])
        cand = [i for i in ul if Y[i, rare] == 1.0]
        rng.shuffle(cand)
        for idx in cand:
            if idx not in unassigned:
                continue
            scores = []
            for s in range(ns):
                dr = (target_pos[s, rare] - curr_pos[s, rare]) / (target_pos[s, rare] + 1e-6)
                cr = (target_pats[s] - curr_pats[s]) / (target_pats[s] + 1e-6)
                if curr_pats[s] >= target_pats[s]:
                    cr -= 10.0
                scores.append(dr * 5.0 + cr)
            b = int(np.argmax(scores))
            split_pats[b].append(pats[idx]); curr_pos[b] += Y[idx]; curr_pats[b] += 1
            unassigned.remove(idx)
    return [set(s) for s in split_pats]


# --------------------------------------------------------------------------------------
# Level extraction
# --------------------------------------------------------------------------------------
def patient_label_vector(pdf: pd.DataFrame, cfg: Config) -> np.ndarray:
    labels = np.zeros(cfg.num_classes, dtype=np.float32)
    labels[0] = 1.0 if (pdf["Disc herniation"] > 0).any() else 0.0
    labels[1] = 1.0 if (pdf["Pfirrman grade"] >= 4).any() else 0.0
    labels[2] = 1.0 if (pdf["Disc narrowing"] > 0).any() else 0.0
    labels[3] = 1.0 if (pdf["Spondylolisthesis"] > 0).any() else 0.0
    labels[4] = 1.0 if (pdf["Modic"] > 0).any() else 0.0
    labels[5] = 1.0 if (pdf["Disc bulging"] > 0).any() else 0.0
    labels[6] = 1.0 if ((pdf["UP endplate"] > 0) | (pdf["LOW endplate"] > 0)).any() else 0.0
    return labels


def level_label_vector(row: pd.Series) -> np.ndarray:
    return np.array([
        1.0 if row["Disc herniation"] > 0 else 0.0,
        1.0 if row["Pfirrman grade"] >= 4 else 0.0,
        1.0 if row["Disc narrowing"] > 0 else 0.0,
        1.0 if row["Spondylolisthesis"] > 0 else 0.0,
        1.0 if row["Modic"] > 0 else 0.0,
        1.0 if row["Disc bulging"] > 0 else 0.0,
        1.0 if ((row["UP endplate"] > 0) or (row["LOW endplate"] > 0)) else 0.0,
    ], dtype=np.float32)


def extract_levels_from_series(img_path: str, mask_path: str, rows: Optional[pd.DataFrame],
                               cfg: Config) -> Tuple[List[Dict], Dict]:
    """Returns level crops for one series; labels attached only when mask/CSV level counts agree."""
    import SimpleITK as sitk

    img = sitk.DICOMOrient(sitk.ReadImage(img_path), "LPS")
    msk = sitk.DICOMOrient(sitk.ReadImage(mask_path), "LPS")
    vol = sitk.GetArrayFromImage(img).astype(np.float32)      # [SI, AP, LR]
    m = sitk.GetArrayFromImage(msk)                            # [SI, AP, LR]
    if vol.shape != m.shape:
        return [], {"status": "shape_mismatch"}

    p1, p99 = np.percentile(vol, 1), np.percentile(vol, 99)
    vol = np.clip((vol - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)

    discs = sorted(int(l) for l in np.unique(m) if 200 < l < 300)
    if not discs:
        return [], {"status": "no_discs"}

    # inferior -> superior (SI index ascending)
    cents = {}
    for l in discs:
        z, y, x = np.nonzero(m == l)
        cents[l] = (z.mean(), y.mean(), z.max() - z.min() + 1, y.max() - y.min() + 1, x, z, y)

    order = sorted(discs, key=lambda l: cents[l][0])
    labelled = rows is not None and len(rows) == len(order)

    samples = []
    for rank, l in enumerate(order):
        zc, yc, h_disc, w_disc, xs, zz, yy = cents[l]
        xs_u, xs_c = np.unique(xs, return_counts=True)
        x_mid = int(xs_u[np.argmax(xs_c)])
        h = int(max(h_disc * cfg.crop_si_factor, cfg.crop_min_si))
        w = int(max(w_disc * cfg.crop_ap_factor, cfg.crop_min_ap))
        si, ap = int(round(zc)), int(round(yc))
        si0, si1 = si - h // 2, si + h // 2
        ap0, ap1 = ap - w // 2, ap + w // 2
        # shift instead of shrinking when hitting the border
        if si0 < 0:
            si1 -= si0; si0 = 0
        if si1 > vol.shape[0]:
            si0 = max(0, si0 - (si1 - vol.shape[0])); si1 = vol.shape[0]
        if ap0 < 0:
            ap1 -= ap0; ap0 = 0
        if ap1 > vol.shape[1]:
            ap0 = max(0, ap0 - (ap1 - vol.shape[1])); ap1 = vol.shape[1]

        chans = []
        for off in (-1, 0, 1):
            xk = min(max(x_mid + off, 0), vol.shape[2] - 1)
            crop = torch.tensor(vol[si0:si1, ap0:ap1, xk])
            crop = crop.unsqueeze(0).unsqueeze(0)
            crop = F.interpolate(crop, size=(cfg.image_size, cfg.image_size),
                                 mode="bilinear", align_corners=False).squeeze()
            chans.append(crop)
        vec = level_label_vector(rows.iloc[rank]) if labelled else np.zeros(cfg.num_classes, np.float32)
        samples.append({
            "image": torch.stack(chans),
            "labels": vec,
            "labeled": bool(labelled),
            "level_rank": rank,
            "disc_label": l,
        })
    return samples, {"status": "ok", "n_levels": len(order), "labelled": labelled}


def build_split(data_dir: str, cfg: Config):
    gradings = pd.read_csv(os.path.join(data_dir, "radiological_gradings.csv"))
    idir = os.path.join(data_dir, "images")
    mdir = os.path.join(data_dir, "masks")

    # patient-level labels + split records (T1/T2 only, to reproduce the old split exactly)
    pat_rows: Dict[str, pd.DataFrame] = {}
    pat_labels: Dict[str, np.ndarray] = {}
    for pid, pdf in gradings.groupby("Patient"):
        key = f"SPIDER_{pid}"
        pat_rows[key] = pdf.sort_values("IVD label").reset_index(drop=True)
        pat_labels[key] = patient_label_vector(pdf, cfg)

    split_basis = [{"patient_id": p, "labels": pat_labels[p]} for p in sorted(pat_labels)
                   if any(os.path.exists(os.path.join(idir, f"{p.split('_')[1]}_{s}.mha")) for s in ("t1", "t2"))]
    tr, va, te = multilabel_stratified_patient_split(split_basis, (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio), SEED)

    split_of = {}
    for name, s in (("train", tr), ("val", va), ("test", te)):
        for p in s:
            split_of[p] = name

    bags: Dict[str, List[Dict]] = {}
    stats = {"ok_labeled": 0, "ok_unlabeled": 0, "skipped": 0}
    t0 = time.time()
    for pid in sorted(split_of):
        num = pid.split("_")[1]
        rows = pat_rows[pid]
        plist = []
        for seq, suffix in (("T1", "t1"), ("T2", "t2")):
            ip = os.path.join(idir, f"{num}_{suffix}.mha")
            mp = os.path.join(mdir, f"{num}_{suffix}.mha")
            if not (os.path.exists(ip) and os.path.exists(mp)):
                continue
            try:
                samples, info = extract_levels_from_series(ip, mp, rows, cfg)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] {pid} {seq}: {exc}")
                continue
            for s in samples:
                s["series"] = seq
                s["patient_id"] = pid
            if info["status"] == "ok":
                stats["ok_labeled" if info["labelled"] else "ok_unlabeled"] += 1
                plist.extend(samples)
            else:
                stats["skipped"] += 1
        if plist:
            bags[pid] = plist
    print(f"[LEVEL] {sum(len(v) for v in bags.values())} level crops / {len(bags)} patients "
          f"in {time.time()-t0:.1f}s | series labeled={stats['ok_labeled']} "
          f"unlabeled={stats['ok_unlabeled']} skipped={stats['skipped']}")

    for name in ("train", "val", "test"):
        pids = [p for p in bags if split_of[p] == name]
        nlev = sum(len(bags[p]) for p in pids)
        print(f"  {name}: {len(pids)} patients / {nlev} level crops")
    return bags, split_of, pat_labels, pat_rows


# --------------------------------------------------------------------------------------
# Model / loss / metrics
# --------------------------------------------------------------------------------------
import open_clip


def build_text_prototypes(cfg):
    tok = open_clip.get_tokenizer(cfg.backbone_name)
    tmp, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
    tmp = tmp.to(device).eval()
    pos = [f"A sagittal lumbar spine MRI showing severe {c.replace('_',' ')}." for c in cfg.classes]
    neg = [f"A normal sagittal lumbar spine MRI with absence of {c.replace('_',' ')}." for c in cfg.classes]
    with torch.no_grad():
        p = F.normalize(tmp.encode_text(tok(pos).to(device)), dim=-1)
        n = F.normalize(tmp.encode_text(tok(neg).to(device)), dim=-1)
        protos = F.normalize(p - n, dim=-1).cpu()
    del tmp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return protos


class SpineEncoder(nn.Module):
    def __init__(self, cfg, protos, freeze_mode="fixed"):
        super().__init__()
        self.clip_model, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
        self.clip_model = self.clip_model.to(device)
        for p in self.clip_model.text.parameters():
            p.requires_grad = False
        prefixes = ("trunk.blocks.10.", "trunk.blocks.11.", "trunk.norm.",
                    "trunk.fc_norm.", "trunk.head.", "head.")
        for name, p in self.clip_model.visual.named_parameters():
            p.requires_grad = name.startswith(prefixes)
        self.register_buffer("text_prototypes", protos.to(device))
        print(f"[MODEL] trainable backbone params: "
              f"{sum(p.numel() for p in self.clip_model.parameters() if p.requires_grad)/1e6:.1f}M")

    def features(self, images):
        return F.normalize(self.clip_model.encode_image(images), dim=-1)

    def proto(self, f):
        w = F.normalize(self.text_prototypes, dim=-1)
        return torch.matmul(f, w.T) * 2.5


class LevelModel(nn.Module):
    def __init__(self, cfg, protos):
        super().__init__()
        self.encoder = SpineEncoder(cfg, protos)
        self.mlp = nn.Sequential(nn.LayerNorm(cfg.embed_dim), nn.Linear(cfg.embed_dim, 256),
                                 nn.GELU(), nn.Dropout(0.40), nn.Linear(256, cfg.num_classes))
        self.vlm_weight = nn.Parameter(torch.tensor(0.25, device=device))

    def forward(self, images):
        f = self.encoder.features(images)
        return self.mlp(f) + self.vlm_weight * self.encoder.proto(f)


class CBASL(nn.Module):
    def __init__(self, pos_counts, n_total, gn=3.0, gp=1.0, m=0.05, power=0.35):
        super().__init__()
        self.gn, self.gp, self.m, self.eps = gn, gp, m, 1e-7
        freq = torch.tensor(pos_counts, dtype=torch.float32).clamp(min=1.0)
        raw = ((n_total / freq) ** power).to(device)
        self.w = (raw / raw.mean()).unsqueeze(0)

    def forward(self, logits, targets):
        p = torch.clamp(torch.sigmoid(logits), self.eps, 1 - self.eps)
        pn = (p - self.m).clamp(min=0.0)
        lp = -targets * ((1 - p) ** self.gp) * torch.log(p)
        ln = -(1 - targets) * (pn ** self.gn) * torch.log((1 - pn).clamp(min=self.eps))
        return (self.w * lp + ln).sum(-1).mean()


def compute_metrics(P, T, th):
    K = T.shape[1]
    pred = (P >= th).astype(int)
    rec = [recall_score(T[:, c], pred[:, c], zero_division=0) for c in range(K)]
    pre = [precision_score(T[:, c], pred[:, c], zero_division=0) for c in range(K)]
    f1 = [f1_score(T[:, c], pred[:, c], zero_division=0) for c in range(K)]
    A, AP = [], []
    for c in range(K):
        try:
            v = roc_auc_score(T[:, c], P[:, c])
            if np.isfinite(v):
                A.append(v)
        except ValueError:
            pass
        try:
            pr, rc, _ = precision_recall_curve(T[:, c], P[:, c])
            AP.append(auc(rc, pr))
        except ValueError:
            pass
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    return {"recall": mean(rec), "precision": mean(pre), "f1": mean(f1), "auc": mean(A), "auprc": mean(AP)}


def per_class(P, T, th, classes):
    out = []
    for c, name in enumerate(classes):
        y = T[:, c]
        pred = (P[:, c] >= th).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
        try:
            a = float(roc_auc_score(y, P[:, c]))
        except ValueError:
            a = float("nan")
        try:
            pr, rc, _ = precision_recall_curve(y, P[:, c])
            ap = float(auc(rc, pr))
        except ValueError:
            ap = float("nan")
        out.append({"class": name, "positives": int(y.sum()), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "recall": tp / (tp + fn) if tp + fn else 0.0,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                    "auc": a, "auprc": ap})
    return out


def bootstrap_ci(P, T, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(T)
    A, AP = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        p, t = P[idx], T[idx]
        a, q = [], []
        for c in range(t.shape[1]):
            if t[:, c].min() == t[:, c].max():
                continue
            a.append(roc_auc_score(t[:, c], p[:, c]))
            pr, rc, _ = precision_recall_curve(t[:, c], p[:, c])
            q.append(auc(rc, pr))
        A.append(np.mean(a)); AP.append(np.mean(q))
    return {"auc_ci95": [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))],
            "auprc_ci95": [float(np.percentile(AP, 2.5)), float(np.percentile(AP, 97.5))]}


class LevelDataset(Dataset):
    def __init__(self, items, is_train):
        self.items = items
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = r["image"]
        if self.is_train:
            scale = 1.0 + (random.random() - 0.5) * 0.25
            img = torch.clamp(img * scale, 0.0, 1.0)
            if random.random() < 0.3:
                img = torch.clamp(img + torch.randn_like(img) * 0.02, 0.0, 1.0)
        return {"image": img,
                "labels": torch.tensor(np.asarray(r["labels"], dtype=np.float32)),
                "patient_id": r["patient_id"]}


@torch.no_grad()
def predict_levels(model, items, batch=64):
    model.eval()
    out = {}
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        imgs = torch.stack([c["image"] for c in chunk]).to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(imgs)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        for c, p in zip(chunk, probs):
            out.setdefault(c["patient_id"], []).append(p)
    return out


def patient_probs(level_probs, pat_labels, mode="max"):
    pids, P, T = [], [], []
    for pid, arr in sorted(level_probs.items()):
        a = np.array(arr)
        agg = a.max(0) if mode == "max" else a.mean(0)
        pids.append(pid); P.append(agg); T.append(pat_labels[pid])
    return np.array(P), np.array(T), pids


def train_one(bags, split_of, pat_labels, cfg, protos, seed=42, tag="level",
              train_pids=None, balanced=False):
    seed_everything(seed)
    use_pids = train_pids if train_pids is not None else [p for p in bags if split_of[p] == "train"]
    train_items = [s for p in use_pids for s in bags[p] if s["labeled"]]
    pos = np.sum([s["labels"] for s in train_items], axis=0)
    print(f"[TRAIN] {len(train_items)} level crops | positives per class: "
          f"{dict(zip(cfg.classes, [int(x) for x in pos]))}")
    crit = CBASL(pos, len(train_items), cfg.asl_gamma_neg, cfg.asl_gamma_pos,
                 cfg.asl_margin, cfg.rarity_power)
    model = LevelModel(cfg, protos).to(device)
    vit = [p for p in model.encoder.clip_model.visual.parameters() if p.requires_grad]
    other = [p for n, p in model.named_parameters() if not n.startswith("encoder.clip_model.visual.")]
    opt = torch.optim.AdamW([{"params": vit, "lr": cfg.lr_vit, "weight_decay": cfg.weight_decay},
                             {"params": other, "lr": cfg.lr_cls, "weight_decay": cfg.weight_decay * 0.1}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    if balanced:
        from torch.utils.data import WeightedRandomSampler
        freq = np.maximum(pos / max(len(train_items), 1), 1e-3)
        weights = []
        for s in train_items:
            w = [1.0 / freq[c] for c in range(cfg.num_classes) if s["labels"][c] > 0]
            weights.append(max(w) if w else 0.2)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        loader = DataLoader(LevelDataset(train_items, True), batch_size=cfg.batch_size,
                            sampler=sampler, drop_last=False, num_workers=2, pin_memory=True)
    else:
        loader = DataLoader(LevelDataset(train_items, True), batch_size=cfg.batch_size, shuffle=True,
                            drop_last=False, num_workers=2, pin_memory=True)
    val_items = [s for p in bags if split_of[p] == "val" for s in bags[p]]
    hist = {"train_loss": [], "val_auprc": [], "val_auc": []}
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        tot = 0.0
        opt.zero_grad()
        for bi, batch in enumerate(loader):
            imgs = batch["image"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = crit(model(imgs), y) / cfg.accum_steps
            scaler.scale(loss).backward()
            if (bi + 1) % cfg.accum_steps == 0 or (bi + 1) == len(loader):
                scaler.step(opt); scaler.update(); opt.zero_grad()
            tot += loss.item() * cfg.accum_steps
        sched.step()
        hist["train_loss"].append(tot / len(loader))
        vp, vt, _ = patient_probs(predict_levels(model, val_items), pat_labels)
        m = compute_metrics(vp, vt, 0.70)
        hist["val_auprc"].append(m["auprc"]); hist["val_auc"].append(m["auc"])
        improved = m["auprc"] > best + 1e-5
        if improved:
            best, best_ep, bad = m["auprc"], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        print(f"[{tag}] ep{ep:02d} loss={hist['train_loss'][-1]:.4f} val_AUPRC={m['auprc']:.4f} "
              f"val_AUC={m['auc']:.4f} {'*' if improved else f'pat {bad}/{cfg.patience}'}")
        if bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "epochs_run": len(hist["train_loss"]), "history": hist,
                   "n_train_levels": len(train_items), "positives": pos.tolist()}


def main():
    data_dir = prepare_data(DATA_DIR)
    bags, split_of, pat_labels, pat_rows = build_split(data_dir, cfg)
    protos = build_text_prototypes(cfg)

    test_items = [s for p in bags if split_of[p] == "test" for s in bags[p]]
    val_items = [s for p in bags if split_of[p] == "val" for s in bags[p]]

    def evaluate(model, tag):
        VP, VT, _ = patient_probs(predict_levels(model, val_items), pat_labels)
        P, T, pids = patient_probs(predict_levels(model, test_items), pat_labels)
        m70, m50 = compute_metrics(P, T, 0.70), compute_metrics(P, T, 0.50)
        print(f"[{tag}] test th0.70 P={m70['precision']:.4f} R={m70['recall']:.4f} "
              f"AUC={m70['auc']:.4f} AUPRC={m70['auprc']:.4f} | val AUPRC={compute_metrics(VP,VT,0.7)['auprc']:.4f}")
        return {"th070": m70, "th050": m50, "val": compute_metrics(VP, VT, 0.70),
                "val_probs": VP, "val_targets": VT, "test_probs": P, "test_targets": T,
                "pids": pids}

    results = {"config": asdict(cfg), "runs": {}, "learning_curve": []}

    # ---- 3 seeds
    for seed in (42, 43, 44):
        t0 = time.time()
        model, meta = train_one(bags, split_of, pat_labels, cfg, protos, seed=seed, tag=f"L{seed}")
        ev = evaluate(model, f"L{seed}")
        results["runs"][f"L{seed}"] = {
            "meta": meta, "th070": ev["th070"], "th050": ev["th050"], "val": ev["val"],
            "per_class_th070": per_class(ev["test_probs"], ev["test_targets"], 0.70, cfg.classes),
            "seconds": round(time.time() - t0, 1)}
        np.savez_compressed(os.path.join(WORK_DIR, f"probs_L{seed}.npz"),
                            probs=ev["test_probs"], targets=ev["test_targets"],
                            val_probs=ev["val_probs"], val_targets=ev["val_targets"],
                            pids=np.array(ev["pids"]))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- learning curve (fraction of TRAIN patients, seed 42)
    train_pids_all = sorted([p for p in bags if split_of[p] == "train"])
    rng = np.random.RandomState(7)
    for frac in (0.25, 0.50, 0.75, 1.00):
        n = max(10, int(round(frac * len(train_pids_all))))
        sub = sorted(rng.choice(train_pids_all, n, replace=False).tolist())
        model, meta = train_one(bags, split_of, pat_labels, cfg, protos, seed=42,
                                tag=f"LC{int(frac*100)}", train_pids=sub)
        ev = evaluate(model, f"LC{int(frac*100)}")
        results["learning_curve"].append({
            "fraction": frac, "n_train_patients": n, "n_train_levels": meta["n_train_levels"],
            "best_epoch": meta["best_epoch"], "val": ev["val"], "test": ev["th070"]})
        np.savez_compressed(os.path.join(WORK_DIR, f"probs_LC{int(frac*100)}.npz"),
                            probs=ev["test_probs"], targets=ev["test_targets"],
                            val_probs=ev["val_probs"], val_targets=ev["val_targets"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[LC {frac:.2f}] train patients={n} levels={meta['n_train_levels']}")

    # ---- class-balanced sampling (1 seed)
    model, meta = train_one(bags, split_of, pat_labels, cfg, protos, seed=42, tag="BAL", balanced=True)
    ev = evaluate(model, "BAL")
    results["runs"]["BAL"] = {"meta": meta, "th070": ev["th070"], "th050": ev["th050"],
                              "val": ev["val"],
                              "per_class_th070": per_class(ev["test_probs"], ev["test_targets"], 0.70, cfg.classes)}
    np.savez_compressed(os.path.join(WORK_DIR, "probs_BAL.npz"),
                        probs=ev["test_probs"], targets=ev["test_targets"],
                        val_probs=ev["val_probs"], val_targets=ev["val_targets"],
                        pids=np.array(ev["pids"]))

    with open(os.path.join(WORK_DIR, "results_level_v2.json"), "w") as fh:
        json.dump({k: v for k, v in results.items()}, fh, indent=2, default=float)
    print("[DONE]")


if __name__ == "__main__":
    main()
