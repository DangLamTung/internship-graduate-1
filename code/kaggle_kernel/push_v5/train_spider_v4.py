#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPIDER v4 - vượt paper: 2.5D input + attention-MIL theo bệnh nhân + đa series.

Screening kernel: 4 biến thể, cùng split bệnh nhân (seed 42) với v3 để so sánh trực tiếp.

  V1_25d_slice      : 2.5D (3 lát liền kề) + train theo lát cắt + top-3 pooling
  V2_25d_mil        : 2.5D + attention-MIL, chỉ series T1/T2
  V3_25d_mil_space  : 2.5D + attention-MIL + thêm series T2 SPACE (447 series)
  V4_25d_mil_aux    : như V3 + slice-level auxiliary loss (lambda = 0.3)

Mỗi biến thể chọn checkpoint theo patient-level val AUPRC, đánh giá trên holdout 43 bệnh nhân
ở theta = 0.70 (paper), theta = 0.50, và theta* chọn trên validation (tối đa macro-F1).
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
from typing import Dict, List, Optional, Set, Tuple

IS_KAGGLE = os.path.exists("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
WORK_DIR = "/kaggle/working" if IS_KAGGLE else os.path.abspath("./kaggle_kernel/out_v4")
DATA_DIR = "/tmp/spider" if IS_KAGGLE else os.path.abspath("./data/spider")
os.makedirs(WORK_DIR, exist_ok=True)

print(f"[INFO] Kaggle={IS_KAGGLE} work={WORK_DIR} data={DATA_DIR}")

if IS_KAGGLE:
    print("[INFO] Installing dependencies ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "open_clip_torch", "huggingface_hub", "SimpleITK", "timm",
         "scikit-learn", "pandas"],
        check=True,
    )

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (auc, average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

SEED = 42


def seed_everything(seed: int = 42) -> None:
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
if torch.cuda.is_available():
    print(f"[INFO] GPU={torch.cuda.get_device_name(0)} "
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")


# --------------------------------------------------------------------------------------
@dataclass
class Config:
    classes: Tuple[str, ...] = (
        "disc_herniation", "disc_degeneration", "disc_narrowing", "spondylolisthesis",
        "modic_changes", "disc_bulging", "endplate_irregularity",
    )
    num_classes: int = 7
    slices_per_volume: int = 16
    image_size: int = 224
    backbone_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    embed_dim: int = 512
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    batch_size: int = 32
    bag_batch_size: int = 8
    bag_slices: int = 16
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
    aux_weight: float = 0.3
    use_roi: bool = True
    roi_margin: float = 0.22


cfg = Config()


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
ZENODO_URLS = {
    "radiological_gradings.csv": "https://zenodo.org/api/records/10159290/files/radiological_gradings.csv/content",
    "overview.csv": "https://zenodo.org/api/records/10159290/files/overview.csv/content",
    "images.zip": "https://zenodo.org/api/records/10159290/files/images.zip/content",
    "masks.zip": "https://zenodo.org/api/records/10159290/files/masks.zip/content",
}


def auto_download_spider(dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    has_aria = shutil.which("aria2c")
    if not has_aria and IS_KAGGLE:
        print("[DATA] installing aria2 ...")
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=False)
        has_aria = shutil.which("aria2c")
    for fname, url in ZENODO_URLS.items():
        fpath = os.path.join(dest_dir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            print(f"  [FOUND] {fname}")
            continue
        if has_aria:
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "1M",
                            "--file-allocation=none", "--summary-interval=10",
                            "-d", dest_dir, "-o", fname, url], check=False)
        else:
            subprocess.run(["curl", "-f", "-L", "--retry", "3", "-C", "-",
                            "--progress-bar", "-o", fpath, url], check=False)
    for zname, inner in (("images.zip", "images"), ("masks.zip", "masks")):
        zpath = os.path.join(dest_dir, zname)
        outdir = os.path.join(dest_dir, inner)
        if os.path.exists(zpath) and (not os.path.isdir(outdir) or not os.listdir(outdir)):
            print(f"[DATA] extracting {zname} ...")
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(dest_dir)
    return dest_dir


def find_images_dir(data_dir: str) -> Optional[str]:
    for cand in (os.path.join(data_dir, "images"), os.path.join(data_dir, "images", "images"), data_dir):
        if os.path.isdir(cand) and any(f.endswith(".mha") for f in os.listdir(cand)):
            return cand
    return None


def multilabel_stratified_patient_split(records: List[Dict],
                                        ratios: Tuple[float, ...] = (0.80, 0.20),
                                        seed: int = 42) -> List[Set[str]]:
    pat_to_labels = {}
    for r in records:
        pat_to_labels.setdefault(r["patient_id"], r["labels"])
    pats = sorted(pat_to_labels.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(pats)
    Y = np.array([pat_to_labels[p] for p in pats], dtype=np.float32)
    N, K = Y.shape
    ns = len(ratios)
    total_pos = Y.sum(axis=0)
    target_pos = np.outer(ratios, total_pos)
    target_pats = np.array([int(round(r * N)) for r in ratios])
    split_pats = [[] for _ in range(ns)]
    curr_pos = np.zeros((ns, K), dtype=np.float32)
    curr_pats = np.zeros(ns, dtype=int)
    unassigned = set(range(N))
    while unassigned:
        ul = list(unassigned)
        us = Y[ul].sum(axis=0)
        if us.max() == 0:
            for idx in ul:
                rates = [(target_pats[s] - curr_pats[s]) / (target_pats[s] + 1e-6) for s in range(ns)]
                b = int(np.argmax(rates))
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


def load_spider(data_dir: str, cfg: Config, use_25d: bool = True,
                include_space: bool = True) -> Tuple[Dict, Dict, Dict, torch.Tensor]:
    """Returns patient -> list of slice records (with 2.5D channels), and the patient split."""
    import SimpleITK as sitk

    gradings = os.path.join(data_dir, "radiological_gradings.csv")
    idir = find_images_dir(data_dir)
    masks_dir = os.path.join(data_dir, "masks")
    if not os.path.isdir(masks_dir):
        masks_dir = None
    if not os.path.exists(gradings) or idir is None:
        raise RuntimeError(f"SPIDER missing in {data_dir}")

    df = pd.read_csv(gradings)
    pat_records: Dict[str, List[Dict]] = {}
    split_basis: List[Dict] = []
    t0 = time.time()

    for pat_id, pdf in df.groupby("Patient"):
        labels = np.zeros(cfg.num_classes, dtype=np.float32)
        labels[0] = 1.0 if (pdf["Disc herniation"] > 0).any() else 0.0
        labels[1] = 1.0 if (pdf["Pfirrman grade"] >= 4).any() else 0.0
        labels[2] = 1.0 if (pdf["Disc narrowing"] > 0).any() else 0.0
        labels[3] = 1.0 if (pdf["Spondylolisthesis"] > 0).any() else 0.0
        labels[4] = 1.0 if (pdf["Modic"] > 0).any() else 0.0
        labels[5] = 1.0 if (pdf["Disc bulging"] > 0).any() else 0.0
        labels[6] = 1.0 if ((pdf["UP endplate"] > 0) | (pdf["LOW endplate"] > 0)).any() else 0.0

        pid = f"SPIDER_{pat_id}"
        series = []
        for seq, suffix in (("T1", "t1"), ("T2", "t2"), ("T2SPACE", "t2_SPACE")):
            if seq == "T2SPACE" and not include_space:
                continue
            stem = f"{pat_id}_{suffix}"
            path = os.path.join(idir, f"{stem}.mha")
            if os.path.exists(path):
                series.append((seq, path, stem))

        recs: List[Dict] = []
        for seq, path, stem in series:
            try:
                arr = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
                # SimpleITK returns [z, y, x] while the slice axis is x (the LAST axis).
                # The previous pipeline treated axis 0 as slices -> trained on in-plane strips.
                vol = np.moveaxis(arr, -1, 0)          # [S, H, W]
                p1, p99 = np.percentile(vol, 1), np.percentile(vol, 99)
                vol = np.clip((vol - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)
                S, H, W = vol.shape
                n_sl = min(cfg.slices_per_volume, S)
                idxs = np.linspace(0, S - 1, n_sl).astype(int)

                mvol = None
                if cfg.use_roi:
                    mpath = os.path.join(masks_dir, f"{stem}.mha") if masks_dir else None
                    if mpath and os.path.exists(mpath):
                        try:
                            marr = sitk.GetArrayFromImage(sitk.ReadImage(mpath))
                            if marr.shape == arr.shape:
                                mvol = np.moveaxis(marr, -1, 0)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[WARN] mask {mpath}: {exc}")

                if mvol is None:
                    t = torch.tensor(vol[idxs]).unsqueeze(1)
                    t = F.interpolate(t, size=(cfg.image_size, cfg.image_size),
                                      mode="bilinear", align_corners=False).squeeze(1)
                    for j in range(n_sl):
                        if use_25d:
                            img = torch.stack([t[max(j - 1, 0)], t[j], t[min(j + 1, n_sl - 1)]])
                        else:
                            img = t[j].unsqueeze(0).repeat(3, 1, 1)
                        recs.append({"patient_id": pid, "series_id": f"{pid}_{seq}", "sequence": seq,
                                     "slice_idx": int(j), "image": img, "labels": labels})
                else:
                    for j, i in enumerate(idxs):
                        m = mvol[i]
                        if m.any():
                            ys, xs = np.nonzero(m)
                            y0, y1 = int(ys.min()), int(ys.max()) + 1
                            x0, x1 = int(xs.min()), int(xs.max()) + 1
                            my, mx = int((y1 - y0) * cfg.roi_margin), int((x1 - x0) * cfg.roi_margin)
                            y0, y1 = max(0, y0 - my), min(H, y1 + my)
                            x0, x1 = max(0, x0 - mx), min(W, x1 + mx)
                        else:
                            y0, y1, x0, x1 = 0, H, 0, W
                        chans = []
                        for off in (-1, 0, 1) if use_25d else (0, 0, 0):
                            k = min(max(j + off, 0), n_sl - 1)
                            crop = vol[idxs[k], y0:y1, x0:x1]
                            ct = torch.tensor(crop).unsqueeze(0).unsqueeze(0)
                            ct = F.interpolate(ct, size=(cfg.image_size, cfg.image_size),
                                               mode="bilinear", align_corners=False)
                            chans.append(ct.squeeze())
                        recs.append({"patient_id": pid, "series_id": f"{pid}_{seq}", "sequence": seq,
                                     "slice_idx": int(j), "image": torch.stack(chans), "labels": labels})
                if len(pat_records) < 2 and seq == series[0][0]:
                    print(f"[GEOM] {stem}: array={arr.shape} -> slices={S} inplane={H}x{W} "
                          f"samples={n_sl} roi={'yes' if mvol is not None else 'no'}")
                if seq in ("T1", "T2"):
                    split_basis.append({"patient_id": pid, "labels": labels})
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] {path}: {exc}")
        if recs:
            pat_records[pid] = recs

    n_slices = sum(len(v) for v in pat_records.values())
    print(f"[DATA] {n_slices} slices / {len(pat_records)} patients / "
          f"{len({r['series_id'] for v in pat_records.values() for r in v})} series "
          f"in {time.time() - t0:.1f}s (2.5D={use_25d}, SPACE={include_space})")

    # keep the exact v3 split: stratify on T1/T2 records only
    tr, va, te = multilabel_stratified_patient_split(
        split_basis, (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio), seed=SEED)
    train_bags = {p: pat_records[p] for p in tr if p in pat_records}
    val_bags = {p: pat_records[p] for p in va if p in pat_records}
    test_bags = {p: pat_records[p] for p in te if p in pat_records}

    freqs = np.zeros(cfg.num_classes, dtype=np.float32)
    for recs in train_bags.values():
        freqs += np.asarray(recs[0]["labels"], dtype=np.float32)
    print(f"[SPLIT] train {len(train_bags)} patients | val {len(val_bags)} | test {len(test_bags)}; "
          f"series in train={sum(len({r['series_id'] for r in v}) for v in train_bags.values())}")
    return train_bags, val_bags, test_bags, torch.tensor(freqs)


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------
class SliceDataset(Dataset):
    def __init__(self, bags: Dict[str, List[Dict]], is_train: bool):
        self.items = [r for recs in bags.values() for r in recs]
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
        labels = torch.tensor(np.asarray(r["labels"], dtype=np.float32))
        return {"image": img, "labels": labels, "patient_id": r["patient_id"]}


class BagDataset(Dataset):
    """One sample = one patient bag; training draws a random subset of slices."""

    def __init__(self, bags: Dict[str, List[Dict]], bag_slices: int, is_train: bool):
        self.pids = sorted(bags)
        self.bags = bags
        self.k = bag_slices
        self.is_train = is_train

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        pid = self.pids[i]
        recs = self.bags[pid]
        if self.is_train:
            k = self.k
            # always exactly k slices -> uniform bag shape for the default collate
            idx = np.random.choice(len(recs), k, replace=(len(recs) < k))
            imgs = torch.stack([recs[j]["image"] for j in idx])
        else:
            imgs = torch.stack([r["image"] for r in recs])
        labels = torch.tensor(np.asarray(recs[0]["labels"], dtype=np.float32))
        return {"images": imgs, "labels": labels, "patient_id": pid}


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
import open_clip


def build_text_prototypes(cfg: Config) -> torch.Tensor:
    tok = open_clip.get_tokenizer(cfg.backbone_name)
    tmp, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
    tmp = tmp.to(device).eval()
    pos = [f"A sagittal lumbar spine MRI showing severe {c.replace('_', ' ')}." for c in cfg.classes]
    neg = [f"A normal sagittal lumbar spine MRI with absence of {c.replace('_', ' ')}." for c in cfg.classes]
    with torch.no_grad():
        p = F.normalize(tmp.encode_text(tok(pos).to(device)), dim=-1)
        n = F.normalize(tmp.encode_text(tok(neg).to(device)), dim=-1)
        protos = F.normalize(p - n, dim=-1).cpu()
    del tmp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return protos


class SpineEncoder(nn.Module):
    """BiomedCLIP ViT-B/16 visual encoder with the top-2 blocks (and norm/head) trainable."""

    def __init__(self, cfg: Config, text_prototypes: torch.Tensor, freeze_mode: str = "fixed"):
        super().__init__()
        self.cfg = cfg
        self.clip_model, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
        self.clip_model = self.clip_model.to(device)
        for p in self.clip_model.text.parameters():
            p.requires_grad = False
        if freeze_mode == "legacy":
            for name, param in self.clip_model.visual.named_parameters():
                if "transformer.resblocks" in name:
                    param.requires_grad = int(name.split("transformer.resblocks.")[1].split(".")[0]) >= 10
                elif "conv1" in name or "class_embedding" in name or "positional_embedding" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        else:
            prefixes = ("trunk.blocks.10.", "trunk.blocks.11.", "trunk.norm.",
                        "trunk.fc_norm.", "trunk.head.", "head.")
            for name, param in self.clip_model.visual.named_parameters():
                param.requires_grad = name.startswith(prefixes)
        self.register_buffer("text_prototypes", text_prototypes.to(device))
        tr = sum(p.numel() for p in self.clip_model.parameters() if p.requires_grad)
        print(f"[MODEL] encoder freeze={freeze_mode}: {tr/1e6:.1f}M trainable")

    def features(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip_model.encode_image(images), dim=-1)

    def prototype_logits(self, feats: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.text_prototypes, dim=-1)
        return torch.matmul(feats, w.T) * 2.5


class Head(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim), nn.Linear(cfg.embed_dim, 256), nn.GELU(),
            nn.Dropout(0.40), nn.Linear(256, cfg.num_classes))
        self.vlm_weight = nn.Parameter(torch.tensor(0.25, device=device))

    def forward(self, feats: torch.Tensor, proto_logits: torch.Tensor) -> torch.Tensor:
        return self.mlp(feats) + self.vlm_weight * proto_logits


class SliceModel(nn.Module):
    def __init__(self, cfg: Config, protos: torch.Tensor):
        super().__init__()
        self.encoder = SpineEncoder(cfg, protos, "fixed")
        self.head = Head(cfg)

    def forward(self, images):
        f = self.encoder.features(images)
        return self.head(f, self.encoder.prototype_logits(f))


class MILModel(nn.Module):
    def __init__(self, cfg: Config, protos: torch.Tensor, hidden: int = 128):
        super().__init__()
        self.encoder = SpineEncoder(cfg, protos, "fixed")
        self.att = nn.Sequential(nn.Linear(cfg.embed_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = Head(cfg)

    def forward_bag(self, imgs: torch.Tensor):
        B, S = imgs.shape[0], imgs.shape[1]
        f = self.encoder.features(imgs.reshape(B * S, *imgs.shape[2:])).reshape(B, S, -1)
        a = self.att(f).squeeze(-1)
        w = torch.softmax(a, dim=1)
        bag = (w.unsqueeze(-1) * f).sum(1)
        logits = self.head(bag, self.encoder.prototype_logits(bag))
        return logits, f, w

    @torch.no_grad()
    def bag_logits_from_slices(self, imgs: torch.Tensor):
        f = self.encoder.features(imgs)
        a = self.att(f).squeeze(-1)
        w = torch.softmax(a, dim=0)
        bag = (w.unsqueeze(-1) * f).sum(0, keepdim=True)
        return self.head(bag, self.encoder.prototype_logits(bag)), w


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------
class ClassBalancedAsymmetricLoss(nn.Module):
    def __init__(self, freqs: torch.Tensor, gamma_neg=3.0, gamma_pos=1.0, margin=0.05, power=0.35):
        super().__init__()
        self.gn, self.gp, self.m, self.eps = gamma_neg, gamma_pos, margin, 1e-7
        raw = (freqs.sum() / freqs.clamp(min=1.0).to(device)) ** power
        self.w = (raw / raw.mean()).unsqueeze(0)

    def forward(self, logits, targets):
        p = torch.clamp(torch.sigmoid(logits), self.eps, 1 - self.eps)
        pn = (p - self.m).clamp(min=0.0)
        lp = -targets * ((1 - p) ** self.gp) * torch.log(p)
        ln = -(1 - targets) * (pn ** self.gn) * torch.log((1 - pn).clamp(min=self.eps))
        return (self.w * lp + ln).sum(-1).mean()


# --------------------------------------------------------------------------------------
# Metrics / eval
# --------------------------------------------------------------------------------------
def compute_metrics(probs, targets, thresholds):
    K = targets.shape[1]
    pred = (probs >= thresholds).astype(int)
    rec = [recall_score(targets[:, c], pred[:, c], zero_division=0) for c in range(K)]
    pre = [precision_score(targets[:, c], pred[:, c], zero_division=0) for c in range(K)]
    f1 = [f1_score(targets[:, c], pred[:, c], zero_division=0) for c in range(K)]
    aucs, auprcs, aps = [], [], []
    for c in range(K):
        try:
            v = roc_auc_score(targets[:, c], probs[:, c])
            if np.isfinite(v):
                aucs.append(v)
        except ValueError:
            pass
        try:
            pr, rc, _ = precision_recall_curve(targets[:, c], probs[:, c])
            auprcs.append(auc(rc, pr))
            aps.append(average_precision_score(targets[:, c], probs[:, c]))
        except ValueError:
            pass
    m = lambda v: float(np.mean(v)) if v else float("nan")
    return {"recall": m(rec), "precision": m(pre), "f1": m(f1), "auc": m(aucs),
            "auprc": m(auprcs), "ap": m(aps), "n_classes_scored": len(aucs)}


def per_class(probs, targets, thresholds, classes):
    out = []
    for c, name in enumerate(classes):
        y = targets[:, c]
        pred = (probs[:, c] >= thresholds[c]).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
        try:
            a = float(roc_auc_score(y, probs[:, c]))
        except ValueError:
            a = float("nan")
        try:
            pr, rc, _ = precision_recall_curve(y, probs[:, c])
            ap = float(auc(rc, pr))
        except ValueError:
            ap = float("nan")
        out.append({"class": name, "positives": int(y.sum()), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "recall": tp / (tp + fn) if tp + fn else 0.0,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                    "auc": a, "auprc": ap})
    return out


def best_global_threshold(probs, targets):
    """Single threshold maximising macro-F1 on the validation split."""
    best = (0.5, -1.0)
    for th in np.arange(0.10, 0.91, 0.01):
        m = compute_metrics(probs, targets, np.full(targets.shape[1], th))
        if m["f1"] > best[1]:
            best = (float(th), m["f1"])
    return best[0]


def bootstrap_ci(probs, targets, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(targets)
    a, ap = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        p, t = probs[idx], targets[idx]
        aa, pp = [], []
        for c in range(t.shape[1]):
            if t[:, c].min() == t[:, c].max():
                continue
            aa.append(roc_auc_score(t[:, c], p[:, c]))
            pr, rc, _ = precision_recall_curve(t[:, c], p[:, c])
            pp.append(auc(rc, pr))
        a.append(np.mean(aa)); ap.append(np.mean(pp))
    return {"auc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "auprc_ci95": [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))]}


@torch.no_grad()
def predict_slices(model, loader):
    model.eval()
    probs, gt = {}, {}
    for batch in loader:
        imgs = batch["image"].to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(imgs)
        p = torch.sigmoid(logits).float().cpu().numpy()
        labels = batch["labels"].numpy()
        for i, pid in enumerate(batch["patient_id"]):
            probs.setdefault(pid, []).append(p[i])
            gt.setdefault(pid, labels[i])
    return probs, gt


@torch.no_grad()
def predict_bags(model, bags: Dict[str, List[Dict]]):
    model.eval()
    probs, gt = {}, {}
    for pid in sorted(bags):
        imgs = torch.stack([r["image"] for r in bags[pid]]).to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits, _ = model.bag_logits_from_slices(imgs)
        probs[pid] = torch.sigmoid(logits).float().cpu().numpy()[0]
        gt[pid] = np.asarray(bags[pid][0]["labels"], dtype=np.float32)
    return probs, gt


def aggregate(probs: Dict[str, List[np.ndarray]], gt: Dict[str, np.ndarray], mode="top3"):
    pids = sorted(probs)
    P, T = [], []
    for pid in pids:
        arr = np.array(probs[pid]) if isinstance(probs[pid], list) else np.asarray(probs[pid])[None, :]
        if mode == "top3":
            k = min(3, len(arr))
            agg = np.sort(arr, axis=0)[-k:, :].mean(0)
        elif mode == "max":
            agg = arr.max(0)
        elif mode == "mean":
            agg = arr.mean(0)
        else:
            agg = arr[0]
        P.append(agg); T.append(gt[pid])
    return np.array(P), np.array(T), pids


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def optimizer_for(model, cfg, lr_vit):
    vit = [p for p in model.encoder.clip_model.visual.parameters() if p.requires_grad]
    extra = [p for n, p in model.named_parameters()
             if not n.startswith("encoder.clip_model.visual.")]
    return torch.optim.AdamW([
        {"params": vit, "lr": lr_vit, "weight_decay": cfg.weight_decay},
        {"params": extra, "lr": cfg.lr_cls, "weight_decay": cfg.weight_decay * 0.1},
    ])


def train_slice_model(train_bags, val_bags, cfg, protos, freqs, seed, epochs, tag):
    seed_everything(seed)
    model = SliceModel(cfg, protos).to(device)
    tr = DataLoader(SliceDataset(train_bags, True), batch_size=cfg.batch_size, shuffle=True,
                    drop_last=False, num_workers=2, pin_memory=True)
    va = DataLoader(SliceDataset(val_bags, False), batch_size=cfg.batch_size * 2, shuffle=False,
                    num_workers=2, pin_memory=True)
    crit = ClassBalancedAsymmetricLoss(freqs)
    opt = optimizer_for(model, cfg, cfg.lr_vit)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    hist = {"train_loss": [], "val_auprc": [], "val_auc": []}
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        opt.zero_grad()
        for bi, batch in enumerate(tr):
            imgs = batch["image"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = crit(model(imgs), y) / cfg.accum_steps
            scaler.scale(loss).backward()
            if (bi + 1) % cfg.accum_steps == 0 or (bi + 1) == len(tr):
                scaler.step(opt); scaler.update(); opt.zero_grad()
            tot += loss.item() * cfg.accum_steps
        sched.step()
        hist["train_loss"].append(tot / len(tr))
        vp, vt = predict_slices(model, va)
        P, T, _ = aggregate(vp, vt, "top3")
        m = compute_metrics(P, T, np.full(cfg.num_classes, 0.70))
        hist["val_auprc"].append(m["auprc"]); hist["val_auc"].append(m["auc"])
        improved = m["auprc"] > best + 1e-5
        if improved:
            best, best_ep, bad = m["auprc"], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        print(f"[{tag}] ep{ep:02d} loss={hist['train_loss'][-1]:.4f} "
              f"val_AUPRC={m['auprc']:.4f} val_AUC={m['auc']:.4f} "
              f"{'*' if improved else f'pat {bad}/{cfg.patience}'}")
        if bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"tag": tag, "best_epoch": best_ep, "epochs_run": len(hist["train_loss"]),
                   "history": hist}


def train_mil_model(train_bags, val_bags, cfg, protos, freqs, seed, epochs, tag,
                    use_aux: bool = False, aux_weight: float = 0.3):
    seed_everything(seed)
    model = MILModel(cfg, protos).to(device)
    tr = DataLoader(BagDataset(train_bags, cfg.bag_slices, True), batch_size=cfg.bag_batch_size,
                    shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
    crit = ClassBalancedAsymmetricLoss(freqs)
    opt = optimizer_for(model, cfg, cfg.lr_vit)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    hist = {"train_loss": [], "val_auprc": [], "val_auc": []}
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        opt.zero_grad()
        for bi, batch in enumerate(tr):
            imgs = batch["images"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits, feats, _ = model.forward_bag(imgs)
                loss = crit(logits, y)
                if use_aux:
                    B, S = imgs.shape[0], imgs.shape[1]
                    slice_logits = model.head(feats.reshape(B * S, -1),
                                              model.encoder.prototype_logits(feats.reshape(B * S, -1)))
                    loss = loss + aux_weight * crit(slice_logits, y.repeat_interleave(S, dim=0))
                loss = loss / cfg.accum_steps
            scaler.scale(loss).backward()
            if (bi + 1) % cfg.accum_steps == 0 or (bi + 1) == len(tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad()
            tot += loss.item() * cfg.accum_steps
        sched.step()
        hist["train_loss"].append(tot / len(tr))
        vp, vt = predict_bags(model, val_bags)
        P, T, _ = aggregate(vp, vt, "bag")
        m = compute_metrics(P, T, np.full(cfg.num_classes, 0.70))
        hist["val_auprc"].append(m["auprc"]); hist["val_auc"].append(m["auc"])
        improved = m["auprc"] > best + 1e-5
        if improved:
            best, best_ep, bad = m["auprc"], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        print(f"[{tag}] ep{ep:02d} loss={hist['train_loss'][-1]:.4f} "
              f"val_AUPRC={m['auprc']:.4f} val_AUC={m['auc']:.4f} "
              f"{'*' if improved else f'pat {bad}/{cfg.patience}'}")
        if bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"tag": tag, "best_epoch": best_ep, "epochs_run": len(hist["train_loss"]),
                   "history": hist}


# --------------------------------------------------------------------------------------
def main() -> None:
    data_dir = auto_download_spider(DATA_DIR)
    train_bags, val_bags, test_bags, freqs = load_spider(data_dir, cfg, use_25d=True,
                                                         include_space=True)
    train_bags_12 = {p: [r for r in v if r["sequence"] != "T2SPACE"] for p, v in train_bags.items()}
    val_bags_12 = {p: [r for r in v if r["sequence"] != "T2SPACE"] for p, v in val_bags.items()}
    test_bags_12 = {p: [r for r in v if r["sequence"] != "T2SPACE"] for p, v in test_bags.items()}
    protos = build_text_prototypes(cfg)

    variants = [
        ("R1_roi_s42", dict(kind="slice", bags=(train_bags_12, val_bags_12, test_bags_12), aux=False, seed=42)),
        ("R1_roi_s43", dict(kind="slice", bags=(train_bags_12, val_bags_12, test_bags_12), aux=False, seed=43)),
        ("R1_roi_s44", dict(kind="slice", bags=(train_bags_12, val_bags_12, test_bags_12), aux=False, seed=44)),
    ]
    only = os.environ.get("SPIDER_VARIANTS", "").strip()
    if only:
        keep = only.split(",")
        variants = [v for v in variants if v[0] in keep]

    results: Dict[str, Dict] = {"config": asdict(cfg), "runs": {}}
    for tag, spec in variants:
        try:
            t0 = time.time()
            tr, va, te = spec["bags"]
            if spec["kind"] == "slice":
                model, meta = train_slice_model(tr, va, cfg, protos, freqs, spec["seed"], cfg.epochs, tag)
                vp, vt = predict_slices(model, DataLoader(SliceDataset(te, False),
                                                          batch_size=cfg.batch_size * 2, shuffle=False))
                test_p, test_t, _ = aggregate(vp, vt, "top3")
                val_vp, val_vt = predict_slices(model, DataLoader(SliceDataset(va, False),
                                                                  batch_size=cfg.batch_size * 2, shuffle=False))
                val_p, val_t, _ = aggregate(val_vp, val_vt, "top3")
            else:
                model, meta = train_mil_model(tr, va, cfg, protos, freqs, spec["seed"], cfg.epochs, tag,
                                              use_aux=spec["aux"], aux_weight=cfg.aux_weight)
                vp, vt = predict_bags(model, te)
                test_p, test_t, _ = aggregate(vp, vt, "bag")
                val_vp, val_vt = predict_bags(model, va)
                val_p, val_t, _ = aggregate(val_vp, val_vt, "bag")

            th_star = best_global_threshold(val_p, val_t)
            m70 = compute_metrics(test_p, test_t, np.full(cfg.num_classes, 0.70))
            m50 = compute_metrics(test_p, test_t, np.full(cfg.num_classes, 0.50))
            mst = compute_metrics(test_p, test_t, np.full(cfg.num_classes, th_star))
            res = {"meta": meta, "th_star": th_star,
                   "test": {"th070": m70, "th050": m50, "th_star": mst},
                   "val": compute_metrics(val_p, val_t, np.full(cfg.num_classes, th_star)),
                   "per_class_th070": per_class(test_p, test_t, np.full(cfg.num_classes, 0.70), cfg.classes),
                   "bootstrap": bootstrap_ci(test_p, test_t),
                   "seconds": round(time.time() - t0, 1),
                   "n_test": int(len(test_t))}
            results["runs"][tag] = res
            print(f"[DONE {tag}] sh={th_star:.2f} | th0.70 P={m70['precision']:.4f} R={m70['recall']:.4f} "
                  f"F1={m70['f1']:.4f} AUC={m70['auc']:.4f} AUPRC={m70['auprc']:.4f} | "
                  f"th* P={mst['precision']:.4f} R={mst['recall']:.4f} F1={mst['f1']:.4f} AUPRC={mst['auprc']:.4f}")

            np.savez_compressed(os.path.join(WORK_DIR, f"probs_{tag}.npz"),
                                test_probs=test_p, test_targets=test_t,
                                val_probs=val_p, val_targets=val_t)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {tag}: {exc}")
            traceback.print_exc()
            results["runs"][tag] = {"error": str(exc)}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # comparison
    paper = {"paper Baseline": dict(precision=0.8203, recall=0.4834, auc=0.6021, auprc=0.7116),
             "paper Hybrid": dict(precision=0.6500, recall=0.6814, auc=0.5784, auprc=0.7259)}
    rows = []
    for k, v in paper.items():
        rows.append(dict(model=k, theta="0.70", **v, note="Table 2"))
    for tag, r in results["runs"].items():
        if "error" in r:
            continue
        for key, th in (("th070", "0.70"), ("th050", "0.50"), ("th_star", f"{r['th_star']:.2f}*")):
            m = r["test"][key]
            rows.append(dict(model=tag, theta=th, precision=m["precision"], recall=m["recall"],
                             auc=m["auc"], auprc=m["auprc"], note="this run"))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(WORK_DIR, "comparison_v4.csv"), index=False)

    import re as _re
    fam = {}
    for tag, r in results["runs"].items():
        if "error" in r:
            continue
        fam.setdefault(_re.sub(r"_s\d+$", "", tag), []).append(r)
    agg_rows = []
    for name, rs in fam.items():
        m70 = [r["test"]["th070"] for r in rs]
        rec = {"model": name, "n_seeds": len(rs)}
        for k in ("precision", "recall", "f1", "auc", "auprc"):
            vals = [m[k] for m in m70]
            rec[k] = f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}"
        rec["best_epochs"] = [r["meta"]["best_epoch"] for r in rs]
        agg_rows.append(rec)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(WORK_DIR, "summary_v5.csv"), index=False)
    print("\n[COMPARISON]\n" + df.to_string(index=False))
    print("\n[FAMILY AGGREGATE @ theta=0.70]\n" + agg.to_string(index=False))

    with open(os.path.join(WORK_DIR, "results_v4.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # figure for the best variant by val AUPRC
    best_tag = max((t for t, r in results["runs"].items() if "error" not in r),
                   key=lambda t: results["runs"][t]["val"]["auprc"], default=None)
    if best_tag:
        d = np.load(os.path.join(WORK_DIR, f"probs_{best_tag}.npz"))
        P, T = d["test_probs"], d["test_targets"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for c, name in enumerate(cfg.classes):
            if T[:, c].min() == T[:, c].max():
                continue
            fpr, tpr, _ = roc_curve(T[:, c], P[:, c])
            pr, rc, _ = precision_recall_curve(T[:, c], P[:, c])
            axes[0].plot(fpr, tpr, lw=1.2, label=f"{name[:14]} ({roc_auc_score(T[:, c], P[:, c]):.2f})")
            axes[1].plot(rc, pr, lw=1.2, label=f"{name[:14]} ({auc(rc, pr):.2f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
        axes[0].set_title(f"{best_tag} — ROC"); axes[0].legend(fontsize=7, loc="lower right")
        axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
        axes[1].set_title(f"{best_tag} — PR"); axes[1].legend(fontsize=7, loc="lower left")
        for ax in axes:
            ax.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(WORK_DIR, "curves_v4.png"), dpi=200)
        plt.close(fig)
        print(f"[SAVE] curves_v4.png ({best_tag})")

    print("[DONE] artifacts in", WORK_DIR)


if __name__ == "__main__":
    main()
