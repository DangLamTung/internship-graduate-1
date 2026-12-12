#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPIDER lumbar-spine multi-label benchmark - Kaggle GPU training kernel.

Runs two configurations in one session (dataset is downloaded once):

  Run A "original" : the exact recipe from `spider_biomedclip_kaggle_training.ipynb`
                     (BiomedCLIP ViT-B/16 + clinical text prototypes + CB-ASL,
                      2D slice training, patient-level top-3 pooling).
  Run B "fixed"    : same data / loss / evaluation, but with two defects repaired:
                     (1) backbone layer freezing now matches real timm parameter
                         names (the original silently trained all 86M ViT params);
                     (2) checkpoint selection + early stopping use the *patient-level*
                         validation AUPRC that is actually reported, not slice loss.

All text output is printed (captured by Kaggle) and machine-readable artefacts are
written to /kaggle/working so the report can be generated from them directly.
"""

import copy
import json
import os
import random
import subprocess
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Set, Tuple

IS_KAGGLE = os.path.exists("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
WORK_DIR = "/kaggle/working" if IS_KAGGLE else os.path.abspath("./kaggle_kernel/out")
DATA_DIR = "/tmp/spider" if IS_KAGGLE else os.path.abspath("./data/spider")
os.makedirs(WORK_DIR, exist_ok=True)

print(f"[INFO] Kaggle environment: {IS_KAGGLE}")
print(f"[INFO] Work dir: {WORK_DIR} | data dir: {DATA_DIR}")

if IS_KAGGLE:
    print("[INFO] Installing dependencies ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "open_clip_torch", "huggingface_hub", "SimpleITK", "timm",
         "scikit-learn", "seaborn", "pandas"],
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
import seaborn as sns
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
print(f"[INFO] Device: {device}")
if torch.cuda.is_available():
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB)")


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    classes: Tuple[str, ...] = (
        "disc_herniation",
        "disc_degeneration",
        "disc_narrowing",
        "spondylolisthesis",
        "modic_changes",
        "disc_bulging",
        "endplate_irregularity",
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
    accum_steps: int = 2
    lr_vit: float = 2e-6
    lr_cls: float = 2e-4
    weight_decay: float = 2e-2
    epochs: int = 10
    patience: int = 4

    asl_gamma_neg: float = 3.0
    asl_gamma_pos: float = 1.0
    asl_margin: float = 0.05
    rarity_power: float = 0.35


cfg = Config()
print(f"[INFO] Config: {cfg.slices_per_volume} slices/series, batch {cfg.batch_size} "
      f"x accum {cfg.accum_steps}, classes={cfg.num_classes}")


# --------------------------------------------------------------------------------------
# Dataset acquisition (Zenodo record 10159290)
# --------------------------------------------------------------------------------------
ZENODO_URLS = {
    "radiological_gradings.csv":
        "https://zenodo.org/api/records/10159290/files/radiological_gradings.csv/content",
    "overview.csv":
        "https://zenodo.org/api/records/10159290/files/overview.csv/content",
    "images.zip":
        "https://zenodo.org/api/records/10159290/files/images.zip/content",
}


def check_mounted_kaggle_dataset() -> Optional[str]:
    if os.path.exists("/kaggle/input"):
        for item in os.listdir("/kaggle/input"):
            full = os.path.join("/kaggle/input", item)
            if "spider" in item.lower():
                print(f"[DATASET] Found attached Kaggle dataset: {full}")
                return full
    return None


def auto_download_spider(dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    has_aria = shutil_which("aria2c")
    if not has_aria and IS_KAGGLE:
        print("[DATASET] Installing aria2 ...")
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=False)
        has_aria = shutil_which("aria2c")

    for fname, url in ZENODO_URLS.items():
        fpath = os.path.join(dest_dir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            print(f"  [FOUND] {fname} ({os.path.getsize(fpath) / 1e6:.2f} MB)")
            continue
        t0 = time.time()
        if has_aria:
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "1M",
                            "--file-allocation=none", "--summary-interval=10",
                            "-d", dest_dir, "-o", fname, url], check=False)
        else:
            subprocess.run(["curl", "-f", "-L", "--retry", "3", "-C", "-",
                            "--progress-bar", "-o", fpath, url], check=False)
        print(f"  [DOWNLOADED] {fname} in {time.time() - t0:.1f}s")

    zip_path = os.path.join(dest_dir, "images.zip")
    images_dir = os.path.join(dest_dir, "images")
    if os.path.exists(zip_path) and (not os.path.isdir(images_dir) or len(os.listdir(images_dir)) == 0):
        print("[DATASET] Extracting images.zip ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
    return dest_dir


def shutil_which(cmd: str) -> Optional[str]:
    import shutil
    return shutil.which(cmd)


class SPIDERSliceDataset(Dataset):
    """One sample = one 2D sagittal slice carrying its patient's multi-hot labels."""

    def __init__(self, slice_list: List[Dict], is_train: bool = True):
        self.slice_list = slice_list
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.slice_list)

    def __getitem__(self, idx: int) -> Dict:
        item = self.slice_list[idx]
        img = item["image"]
        labels = item["labels"]
        if not isinstance(img, torch.Tensor):
            img = torch.tensor(img, dtype=torch.float32)
        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.float32)

        if self.is_train:
            # No horizontal flip: laterality matters on sagittal spine MRI.
            scale = 1.0 + (random.random() - 0.5) * 0.25
            img = torch.clamp(img * scale, 0.0, 1.0)
            if random.random() < 0.3:
                img = torch.clamp(img + torch.randn_like(img) * 0.02, 0.0, 1.0)

        return {
            "image": img,
            "labels": labels,
            "patient_id": item["patient_id"],
            "series_id": item["series_id"],
            "slice_idx": item["slice_idx"],
            "sequence": item.get("sequence", "T2"),
        }


def find_spider_images_dir(data_dir: str) -> Optional[str]:
    for cand in (os.path.join(data_dir, "images"),
                 os.path.join(data_dir, "images", "images"),
                 data_dir):
        if os.path.exists(cand):
            mhas = [f for f in os.listdir(cand) if f.endswith(".mha")]
            if mhas:
                print(f"[DATASET] {len(mhas)} .mha volumes in {cand}")
                return cand
    return None


def multilabel_stratified_patient_split(records: List[Dict],
                                        ratios: Tuple[float, ...] = (0.80, 0.20),
                                        seed: int = 42) -> List[Set[str]]:
    """Sechidis et al. (2011) iterative multi-label stratification, patient level."""
    pat_to_labels = {}
    for r in records:
        pat_to_labels.setdefault(r["patient_id"], r["labels"])

    pats = sorted(pat_to_labels.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(pats)

    Y = np.array([pat_to_labels[p] for p in pats], dtype=np.float32)
    N, K = Y.shape
    num_splits = len(ratios)
    total_pos = Y.sum(axis=0)
    target_pos = np.outer(ratios, total_pos)
    target_pats = np.array([int(round(r * N)) for r in ratios])

    split_pats = [[] for _ in range(num_splits)]
    curr_pos = np.zeros((num_splits, K), dtype=np.float32)
    curr_pats = np.zeros(num_splits, dtype=int)
    unassigned = set(range(N))

    while unassigned:
        unassigned_list = list(unassigned)
        unassigned_sum = Y[unassigned_list].sum(axis=0)
        if unassigned_sum.max() == 0:
            for idx in unassigned_list:
                rates = [(target_pats[s] - curr_pats[s]) / (target_pats[s] + 1e-6)
                         for s in range(num_splits)]
                best = int(np.argmax(rates))
                split_pats[best].append(pats[idx])
                curr_pats[best] += 1
            break

        pos_classes = [c for c in range(K) if unassigned_sum[c] > 0]
        rare_c = min(pos_classes, key=lambda c: unassigned_sum[c])
        cand = [idx for idx in unassigned_list if Y[idx, rare_c] == 1.0]
        rng.shuffle(cand)

        for idx in cand:
            if idx not in unassigned:
                continue
            scores = []
            for s in range(num_splits):
                def_rate = (target_pos[s, rare_c] - curr_pos[s, rare_c]) / (target_pos[s, rare_c] + 1e-6)
                cap_rate = (target_pats[s] - curr_pats[s]) / (target_pats[s] + 1e-6)
                if curr_pats[s] >= target_pats[s]:
                    cap_rate -= 10.0
                scores.append(def_rate * 5.0 + cap_rate)
            best = int(np.argmax(scores))
            split_pats[best].append(pats[idx])
            curr_pos[best] += Y[idx]
            curr_pats[best] += 1
            unassigned.remove(idx)

    return [set(s) for s in split_pats]


def load_real_spider_slices(data_dir: str, cfg: Config):
    import SimpleITK as sitk

    gradings_csv = os.path.join(data_dir, "radiological_gradings.csv")
    images_dir = find_spider_images_dir(data_dir)
    if not os.path.exists(gradings_csv) or images_dir is None:
        raise RuntimeError(f"SPIDER files missing in {data_dir}")

    df = pd.read_csv(gradings_csv)
    slice_records: List[Dict] = []
    t0 = time.time()

    for pat_id, pat_df in df.groupby("Patient"):
        labels = np.zeros(cfg.num_classes, dtype=np.float32)
        labels[0] = 1.0 if (pat_df["Disc herniation"] > 0).any() else 0.0
        labels[1] = 1.0 if (pat_df["Pfirrman grade"] >= 4).any() else 0.0
        labels[2] = 1.0 if (pat_df["Disc narrowing"] > 0).any() else 0.0
        labels[3] = 1.0 if (pat_df["Spondylolisthesis"] > 0).any() else 0.0
        labels[4] = 1.0 if (pat_df["Modic"] > 0).any() else 0.0
        labels[5] = 1.0 if (pat_df["Disc bulging"] > 0).any() else 0.0
        labels[6] = 1.0 if ((pat_df["UP endplate"] > 0) | (pat_df["LOW endplate"] > 0)).any() else 0.0

        series = []
        t2 = os.path.join(images_dir, f"{pat_id}_t2.mha")
        t1 = os.path.join(images_dir, f"{pat_id}_t1.mha")
        flat = os.path.join(images_dir, f"{pat_id}.mha")
        if os.path.exists(t2):
            series.append(("T2", t2))
        if os.path.exists(t1):
            series.append(("T1", t1))
        if not series and os.path.exists(flat):
            series.append(("T1/T2", flat))

        for seq_name, mha in series:
            try:
                arr = sitk.GetArrayFromImage(sitk.ReadImage(mha)).astype(np.float32)
                p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)
                arr = np.clip((arr - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)

                idxs = np.linspace(0, arr.shape[0] - 1, cfg.slices_per_volume).astype(int)
                sl = torch.tensor(arr[idxs]).unsqueeze(1).repeat(1, 3, 1, 1)
                sl = F.interpolate(sl, size=(cfg.image_size, cfg.image_size),
                                   mode="bilinear", align_corners=False)
                for s_idx in range(cfg.slices_per_volume):
                    slice_records.append({
                        "patient_id": f"SPIDER_{pat_id}",
                        "series_id": f"SPIDER_{pat_id}_{seq_name}",
                        "sequence": seq_name,
                        "slice_idx": s_idx,
                        "image": sl[s_idx],
                        "labels": labels,
                    })
            except Exception as exc:  # noqa: BLE001
                print(f"[WARNING] skipped {mha}: {exc}")

    if not slice_records:
        raise RuntimeError("No slice records parsed")
    print(f"[DATASET] {len(slice_records)} slices from "
          f"{len(set(r['series_id'] for r in slice_records))} series / "
          f"{len(set(r['patient_id'] for r in slice_records))} patients "
          f"in {time.time() - t0:.1f}s")

    if cfg.val_ratio > 0.0:
        tr, va, te = multilabel_stratified_patient_split(
            slice_records, (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio), seed=SEED)
    else:
        tr, te = multilabel_stratified_patient_split(
            slice_records, (cfg.train_ratio, cfg.test_ratio), seed=SEED)
        va = set()

    train_s = [r for r in slice_records if r["patient_id"] in tr]
    val_s = [r for r in slice_records if r["patient_id"] in va]
    test_s = [r for r in slice_records if r["patient_id"] in te]

    train_labels = np.array([r["labels"] for r in train_s])
    freqs = train_labels.sum(axis=0)

    print(f"[SPLIT] train {len(train_s)} slices / {len(tr)} patients | "
          f"val {len(val_s)} / {len(va)} | test {len(test_s)} / {len(te)}")
    for name, c in zip(cfg.classes, freqs):
        print(f"        {name:<24} {int(c):5d} ({c / len(train_s) * 100:5.1f}%)")
    return train_s, val_s, test_s, torch.tensor(freqs, dtype=torch.float32)


def acquire_spider_dataset(cfg: Config):
    mounted = check_mounted_kaggle_dataset()
    if mounted:
        try:
            return load_real_spider_slices(mounted, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARNING] mounted dataset unusable ({exc}); downloading from Zenodo")
    dl = auto_download_spider(DATA_DIR)
    return load_real_spider_slices(dl, cfg)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
import open_clip


def build_text_prototypes(cfg: Config) -> torch.Tensor:
    tokenizer = open_clip.get_tokenizer(cfg.backbone_name)
    tmp, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
    tmp = tmp.to(device).eval()

    pos_prompts = [f"A sagittal lumbar spine MRI showing severe {c.replace('_', ' ')}."
                   for c in cfg.classes]
    neg_prompts = [f"A normal sagittal lumbar spine MRI with absence of {c.replace('_', ' ')}."
                   for c in cfg.classes]
    with torch.no_grad():
        pos = F.normalize(tmp.encode_text(tokenizer(pos_prompts).to(device)), dim=-1)
        neg = F.normalize(tmp.encode_text(tokenizer(neg_prompts).to(device)), dim=-1)
        protos = F.normalize(pos - neg, dim=-1).cpu()
    del tmp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return protos


class SpineBiomedSliceClassifier(nn.Module):
    """BiomedCLIP ViT-B/16 visual encoder + MLP head + frozen clinical text prototypes."""

    def __init__(self, cfg: Config, text_prototypes: torch.Tensor, freeze_mode: str = "fixed"):
        super().__init__()
        self.cfg = cfg
        self.clip_model, _, _ = open_clip.create_model_and_transforms(cfg.backbone_name)
        self.clip_model = self.clip_model.to(device)
        self.freeze_mode = freeze_mode

        for p in self.clip_model.text.parameters():
            p.requires_grad = False

        if freeze_mode == "legacy":
            # Verbatim logic from the original notebook: open_clip/timm names parameters
            # "visual.trunk.blocks.N", so neither branch ever matches and the whole
            # 86M-parameter ViT stays trainable.
            for name, param in self.clip_model.visual.named_parameters():
                if "transformer.resblocks" in name:
                    block_idx = int(name.split("transformer.resblocks.")[1].split(".")[0])
                    param.requires_grad = block_idx >= 10
                elif "conv1" in name or "class_embedding" in name or "positional_embedding" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        elif freeze_mode == "fixed":
            trainable_prefixes = (
                "trunk.blocks.10.", "trunk.blocks.11.",
                "trunk.norm.", "trunk.fc_norm.", "trunk.head.", "head.",
            )
            for name, param in self.clip_model.visual.named_parameters():
                param.requires_grad = name.startswith(trainable_prefixes)
        else:
            raise ValueError(freeze_mode)

        trainable = sum(p.numel() for p in self.clip_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.clip_model.parameters())
        print(f"[MODEL] freeze_mode={freeze_mode}: "
              f"{trainable / 1e6:.1f}M trainable / {total / 1e6:.1f}M total ViT+text params")

        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, cfg.num_classes),
        )
        self.register_buffer("text_prototypes", text_prototypes.to(device))
        self.vlm_weight = nn.Parameter(torch.tensor(0.25, device=device))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.clip_model.encode_image(images)
        feats_norm = F.normalize(feats, dim=-1)
        mlp_logits = self.classifier(feats_norm)
        w = F.normalize(self.text_prototypes, dim=-1)
        vlm_logits = torch.matmul(feats_norm, w.T) * 2.5
        return mlp_logits + self.vlm_weight * vlm_logits


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------
class ClassBalancedAsymmetricLoss(nn.Module):
    """CB-ASL: asymmetric focusing (gamma+/gamma-) with inverse-frequency power scaling."""

    def __init__(self, class_frequencies: torch.Tensor, gamma_neg: float = 3.0,
                 gamma_pos: float = 1.0, margin: float = 0.05, power: float = 0.35):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.margin = margin
        self.eps = 1e-7
        total = class_frequencies.sum()
        raw = (total / class_frequencies.clamp(min=1.0).to(device)) ** power
        self.class_weights = (raw / raw.mean()).unsqueeze(0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        p = torch.clamp(probs, min=self.eps, max=1.0 - self.eps)
        p_neg = (p - self.margin).clamp(min=0.0)
        loss_pos = -targets * ((1.0 - p) ** self.gamma_pos) * torch.log(p)
        loss_neg = -(1.0 - targets) * (p_neg ** self.gamma_neg) * torch.log((1.0 - p_neg).clamp(min=self.eps))
        weighted = self.class_weights * loss_pos + loss_neg
        return weighted.sum(dim=-1).mean()


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
def pids_ground_truth(records: List[Dict]) -> Dict[str, np.ndarray]:
    gt = {}
    for r in records:
        gt.setdefault(r["patient_id"], np.asarray(r["labels"], dtype=np.float32))
    return gt


@torch.no_grad()
def predict_slices(model: nn.Module, loader: DataLoader) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, np.ndarray]]:
    model.eval()
    probs: Dict[str, List[np.ndarray]] = {}
    gt: Dict[str, np.ndarray] = {}
    for batch in loader:
        images = batch["image"].to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(images)
        p = torch.sigmoid(logits).float().cpu().numpy()
        labels = batch["labels"].numpy()
        for i, pid in enumerate(batch["patient_id"]):
            probs.setdefault(pid, []).append(p[i])
            gt.setdefault(pid, labels[i])
    return probs, gt


def aggregate_patients(probs: Dict[str, List[np.ndarray]], gt: Dict[str, np.ndarray],
                       mode: str = "top3") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """mode: 'max' (paper-style any-slice), 'mean', or 'top3' (robust top-3 slice mean)."""
    pids = sorted(probs.keys())
    out, tgt = [], []
    for pid in pids:
        arr = np.array(probs[pid])
        if mode == "max":
            agg = arr.max(axis=0)
        elif mode == "mean":
            agg = arr.mean(axis=0)
        elif mode == "top3":
            k = min(3, len(arr))
            agg = np.sort(arr, axis=0)[-k:, :].mean(axis=0)
        else:
            raise ValueError(mode)
        out.append(agg)
        tgt.append(gt[pid])
    return np.array(out), np.array(tgt), pids


def compute_metrics(probs: np.ndarray, targets: np.ndarray, thresholds: np.ndarray) -> Dict[str, float]:
    K = targets.shape[1]
    preds = (probs >= thresholds).astype(int)
    recalls = [recall_score(targets[:, c], preds[:, c], zero_division=0) for c in range(K)]
    precisions = [precision_score(targets[:, c], preds[:, c], zero_division=0) for c in range(K)]
    f1s = [f1_score(targets[:, c], preds[:, c], zero_division=0) for c in range(K)]

    aucs, auprcs, aps = [], [], []
    for c in range(K):
        try:
            if np.isfinite(roc_auc_score(targets[:, c], probs[:, c])):
                aucs.append(roc_auc_score(targets[:, c], probs[:, c]))
        except ValueError:
            pass
        try:
            p_curve, r_curve, _ = precision_recall_curve(targets[:, c], probs[:, c])
            # Trapezoidal area under the PR curve - the convention used in the paper's Table 2.
            auprcs.append(auc(r_curve, p_curve))
        except ValueError:
            pass
        try:
            aps.append(average_precision_score(targets[:, c], probs[:, c]))
        except ValueError:
            pass

    def _m(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "recall": _m(recalls),
        "precision": _m(precisions),
        "f1": _m(f1s),
        "auc": _m(aucs),
        "auprc": _m(auprcs),
        "ap": _m(aps),
        "n_classes_scored": len([v for v in aucs if np.isfinite(v)]),
    }


def per_class_report(probs: np.ndarray, targets: np.ndarray, thresholds: np.ndarray,
                     classes: Tuple[str, ...]) -> List[Dict]:
    rows = []
    for c, name in enumerate(classes):
        y = targets[:, c]
        pred = (probs[:, c] >= thresholds[c]).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        try:
            auc_c = float(roc_auc_score(y, probs[:, c]))
        except ValueError:
            auc_c = float("nan")
        try:
            p_curve, r_curve, _ = precision_recall_curve(y, probs[:, c])
            auprc_c = float(auc(r_curve, p_curve))
        except ValueError:
            auprc_c = float("nan")
        try:
            ap_c = float(average_precision_score(y, probs[:, c]))
        except ValueError:
            ap_c = float("nan")
        rows.append({
            "class": name,
            "threshold": float(thresholds[c]),
            "positives": int(y.sum()),
            "negatives": int(len(y) - y.sum()),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
            "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
            "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
            "auc": auc_c,
            "auprc": auprc_c,
            "ap": ap_c,
        })
    return rows


def optimize_thresholds(probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-class threshold maximising balanced accuracy with specificity >= 0.45 guard."""
    K = targets.shape[1]
    out = np.zeros(K)
    grid = np.linspace(0.20, 0.95, 76)
    for c in range(K):
        y = targets[:, c]
        if y.sum() == 0 or y.sum() == len(y):
            out[c] = 0.50
            continue
        best_score, best_th = -1.0, 0.50
        for th in grid:
            pred = (probs[:, c] >= th).astype(int)
            tp = int(((y == 1) & (pred == 1)).sum())
            fp = int(((y == 0) & (pred == 1)).sum())
            tn = int(((y == 0) & (pred == 0)).sum())
            fn = int(((y == 1) & (pred == 0)).sum())
            sens = tp / (tp + fn + 1e-6)
            spec = tn / (tn + fp + 1e-6)
            prec = tp / (tp + fp + 1e-6)
            f1 = 2 * prec * sens / (prec + sens + 1e-6)
            bacc = 0.5 * (sens + spec)
            score = bacc * 0.1 if spec < 0.45 else bacc + 0.15 * f1
            if score > best_score:
                best_score, best_th = score, float(th)
        out[c] = best_th
    return out


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_run(run_name: str, cfg: Config, seed: int, freeze_mode: str, lr_vit: float,
              epochs: int, patience: int, select_metric: str,
              train_loader: DataLoader, val_loader: DataLoader,
              criterion: nn.Module, text_prototypes: torch.Tensor,
              eval_val: bool = True) -> Tuple[nn.Module, Dict]:
    print(f"\n{'=' * 100}\n[RUN {run_name}] seed={seed} freeze={freeze_mode} lr_vit={lr_vit:.1e} "
          f"epochs={epochs} patience={patience} select_on={select_metric}\n{'=' * 100}")
    seed_everything(seed)
    model = SpineBiomedSliceClassifier(cfg, text_prototypes, freeze_mode=freeze_mode).to(device)

    vit_params = [p for p in model.clip_model.visual.parameters() if p.requires_grad]
    cls_params = list(model.classifier.parameters()) + [model.vlm_weight]
    optimizer = torch.optim.AdamW([
        {"params": vit_params, "lr": lr_vit, "weight_decay": cfg.weight_decay},
        {"params": cls_params, "lr": cfg.lr_cls, "weight_decay": cfg.weight_decay * 0.1},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    history = {"train_loss": [], "val_loss": [], "val_macro_auprc": [], "val_macro_auc": [],
               "val_recall@0.7": [], "val_precision@0.7": []}
    best_score = -float("inf")
    best_state = None
    patience_counter = 0
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = criterion(model(images), labels) / cfg.accum_steps
            scaler.scale(loss).backward()
            if (batch_idx + 1) % cfg.accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            total += loss.item() * cfg.accum_steps
        scheduler.step()
        train_loss = total / len(train_loader)
        history["train_loss"].append(train_loss)

        val_loss = float("nan")
        score = -float("inf")
        if eval_val and len(val_loader) > 0:
            model.eval()
            vl, nval = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)
                    labels = batch["labels"].to(device)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        vl += criterion(model(images), labels).item()
                    nval += 1
            val_loss = vl / max(nval, 1)
            history["val_loss"].append(val_loss)

            slice_probs, slice_gt = predict_slices(model, val_loader)
            vp, vt, _ = aggregate_patients(slice_probs, slice_gt, "top3")
            vm = compute_metrics(vp, vt, np.full(cfg.num_classes, 0.70))
            history["val_macro_auprc"].append(vm["auprc"])
            history["val_macro_auc"].append(vm["auc"])
            history["val_recall@0.7"].append(vm["recall"])
            history["val_precision@0.7"].append(vm["precision"])

            if select_metric == "slice_val_loss":
                score = -val_loss
            elif select_metric == "patient_val_auprc":
                score = vm["auprc"] if not np.isnan(vm["auprc"]) else -1.0
            else:
                raise ValueError(select_metric)

        improved = score > best_score + 1e-5
        if improved:
            best_score = score
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if eval_val and len(val_loader) > 0:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_AUPRC={history['val_macro_auprc'][-1]:.4f} "
                  f"val_AUC={history['val_macro_auc'][-1]:.4f} "
                  f"{'* best' if improved else f'patience {patience_counter}/{patience}'}")
        else:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] train_loss={train_loss:.4f}")

        if patience_counter >= patience:
            print(f"[EARLY STOP] stopped at epoch {epoch}; best epoch = {best_epoch}")
            break

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[RUN {run_name}] done in {elapsed:.1f}s, best epoch {best_epoch}, "
          f"best score {best_score:.4f}")
    meta = {"run": run_name, "seed": seed, "freeze_mode": freeze_mode, "lr_vit": lr_vit,
            "epochs_planned": epochs, "epochs_run": len(history["train_loss"]),
            "best_epoch": best_epoch, "select_metric": select_metric,
            "train_seconds": round(elapsed, 1),
            "trainable_backbone_params": int(sum(p.numel() for p in model.clip_model.parameters()
                                                  if p.requires_grad)),
            "history": history}
    return model, meta


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def bootstrap_ci(probs: np.ndarray, targets: np.ndarray, n_boot: int = 2000,
                 seed: int = 0) -> Dict[str, List[float]]:
    """Patient-level bootstrap 95% CI for macro AUC and macro AUPRC (43 test patients)."""
    rng = np.random.RandomState(seed)
    n = len(targets)
    aucs, auprcs = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        p, t = probs[idx], targets[idx]
        a, ap = [], []
        for c in range(t.shape[1]):
            if t[:, c].min() == t[:, c].max():
                continue
            a.append(roc_auc_score(t[:, c], p[:, c]))
            pr, rc, _ = precision_recall_curve(t[:, c], p[:, c])
            ap.append(auc(rc, pr))
        if a:
            aucs.append(float(np.mean(a)))
            auprcs.append(float(np.mean(ap)))
    return {
        "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc_ci95": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "n_boot": n_boot,
    }


def trivial_baselines(targets: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Threshold-free reference points: always-positive (prevalence rule) and always-negative."""
    prev = targets.mean(axis=0)
    f1_pos = 2 * prev / (1.0 + prev)
    return {
        "all_positive": {"recall": 1.0, "precision": float(np.mean(prev)),
                         "f1": float(np.mean(f1_pos)), "auc": 0.5, "auprc": float(np.mean(prev))},
        "all_negative": {"recall": 0.0, "precision": 0.0, "f1": 0.0,
                         "auc": 0.5, "auprc": 0.0},
    }


def main() -> None:
    train_slices, val_slices, test_slices, class_freqs = acquire_spider_dataset(cfg)
    train_loader = DataLoader(SPIDERSliceDataset(train_slices, True), batch_size=cfg.batch_size,
                              shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(SPIDERSliceDataset(val_slices, False), batch_size=cfg.batch_size * 2,
                            shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(SPIDERSliceDataset(test_slices, False), batch_size=cfg.batch_size * 2,
                             shuffle=False, num_workers=2, pin_memory=True)
    print(f"[INFO] loaders: train {len(train_loader)} | val {len(val_loader)} | test {len(test_loader)} batches")

    audit = {"n_slices": len(train_slices) + len(val_slices) + len(test_slices),
             "n_patients": len({r["patient_id"] for r in train_slices + val_slices + test_slices}),
             "splits": {}}
    for split_name, recs in (("train", train_slices), ("val", val_slices), ("test", test_slices)):
        y = np.array([r["labels"] for r in recs]) if recs else np.zeros((0, cfg.num_classes))
        audit["splits"][split_name] = {
            "n_slices": len(recs),
            "n_patients": len({r["patient_id"] for r in recs}),
            "positive_slices": {c: int(y[:, i].sum()) for i, c in enumerate(cfg.classes)},
            "prevalence": {c: (float(y[:, i].mean()) if len(recs) else float("nan"))
                           for i, c in enumerate(cfg.classes)},
        }
    print("\n[DATASET AUDIT]\n" + json.dumps(audit, indent=2))

    text_prototypes = build_text_prototypes(cfg)
    criterion = ClassBalancedAsymmetricLoss(
        class_freqs, cfg.asl_gamma_neg, cfg.asl_gamma_pos, cfg.asl_margin, cfg.rarity_power)

    seeds = (42, 43, 44)
    specs = {
        "A_original": dict(freeze_mode="legacy", lr_vit=cfg.lr_vit, epochs=cfg.epochs,
                           patience=cfg.patience, select_metric="slice_val_loss"),
        "B_fixed": dict(freeze_mode="fixed", lr_vit=2e-5, epochs=12,
                        patience=4, select_metric="patient_val_auprc"),
    }
    only = os.environ.get("SPIDER_RUNS", "").strip()
    if only:
        specs = {k: v for k, v in specs.items() if k in only.split(",")}
        print(f"[INFO] restricted configs: {list(specs)}")

    all_results: Dict[str, Dict] = {"config": asdict(cfg), "dataset": audit, "runs": {}}
    trivial_reference: Optional[Dict] = None

    for cfg_name, kwargs in specs.items():
        for seed in seeds:
            run_name = f"{cfg_name}_s{seed}"
            try:
                model, meta = train_run(run_name, cfg, seed=seed, **kwargs,
                                        train_loader=train_loader, val_loader=val_loader,
                                        criterion=criterion, text_prototypes=text_prototypes)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] run {run_name} failed: {exc}")
                traceback.print_exc()
                all_results["runs"][run_name] = {"error": str(exc)}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            slice_probs, slice_gt = predict_slices(model, test_loader)
            test_p, test_t, test_pids = aggregate_patients(slice_probs, slice_gt, "top3")
            test_pmax, _, _ = aggregate_patients(slice_probs, slice_gt, "max")

            val_p, val_t = None, None
            if val_slices:
                val_slice_probs, val_gt = predict_slices(model, val_loader)
                val_p, val_t, _ = aggregate_patients(val_slice_probs, val_gt, "top3")
                th_star = optimize_thresholds(val_p, val_t)
            else:
                th_star = np.full(cfg.num_classes, 0.70)

            th70 = np.full(cfg.num_classes, 0.70)
            th50 = np.full(cfg.num_classes, 0.50)

            res = {
                "meta": meta,
                "test": {
                    "th_0.70_top3": compute_metrics(test_p, test_t, th70),
                    "th_0.50_top3": compute_metrics(test_p, test_t, th50),
                    "calibrated_top3": compute_metrics(test_p, test_t, th_star),
                    "th_0.70_maxpool": compute_metrics(test_pmax, test_t, th70),
                },
                "per_class_th070": per_class_report(test_p, test_t, th70, cfg.classes),
                "per_class_calibrated": per_class_report(test_p, test_t, th_star, cfg.classes),
                "thresholds": {"paper": th70.tolist(), "standard": th50.tolist(),
                               "calibrated": th_star.tolist()},
                "n_test_patients": int(len(test_pids)),
                "val": compute_metrics(val_p, val_t, th70) if val_p is not None else None,
                "bootstrap": bootstrap_ci(test_p, test_t),
            }
            if trivial_reference is None:
                trivial_reference = trivial_baselines(test_t)
                all_results["trivial"] = trivial_reference
            all_results["runs"][run_name] = res

            np.savez_compressed(
                os.path.join(WORK_DIR, f"probs_{run_name}.npz"),
                test_probs=test_p, test_targets=test_t,
                test_probs_maxpool=test_pmax, test_pids=np.array(test_pids),
                val_probs=val_p if val_p is not None else np.zeros((0, cfg.num_classes)),
                val_targets=val_t if val_t is not None else np.zeros((0, cfg.num_classes)),
            )

            m70 = res["test"]["th_0.70_top3"]
            ci = res["bootstrap"]
            print(f"\n[RESULT {run_name}] n={len(test_pids)} | th=0.70: R={m70['recall']:.4f} "
                  f"P={m70['precision']:.4f} F1={m70['f1']:.4f} AUC={m70['auc']:.4f} "
                  f"AUPRC={m70['auprc']:.4f} | AUC 95%CI [{ci['auc_ci95'][0]:.3f}, {ci['auc_ci95'][1]:.3f}]")
            for key in ("th_0.50_top3", "calibrated_top3", "th_0.70_maxpool"):
                m = res["test"][key]
                print(f"  {key:<18} R={m['recall']:.4f} P={m['precision']:.4f} "
                      f"F1={m['f1']:.4f} AUC={m['auc']:.4f} AUPRC={m['auprc']:.4f}")

            if seed == 42:
                fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
                h = meta["history"]
                axes[0].plot(range(1, len(h["train_loss"]) + 1), h["train_loss"], "b-o", ms=4, label="Train loss")
                if h["val_loss"]:
                    axes[0].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], "r--s", ms=4, label="Val loss")
                    axes[0].axvline(meta["best_epoch"], color="k", ls=":", label=f"best ep {meta['best_epoch']}")
                axes[0].set_title(f"{cfg_name} (seed {seed}): loss")
                axes[0].set_xlabel("epoch"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)

                for c, name in enumerate(cfg.classes):
                    if test_t[:, c].min() == test_t[:, c].max():
                        continue
                    fpr, tpr, _ = roc_curve(test_t[:, c], test_p[:, c])
                    axes[1].plot(fpr, tpr, lw=1.5,
                                 label=f"{name[:14]} ({roc_auc_score(test_t[:, c], test_p[:, c]):.2f})")
                axes[1].plot([0, 1], [0, 1], "k--", lw=1)
                axes[1].set_title(f"{cfg_name}: patient ROC (macro {m70['auc']:.3f})")
                axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
                axes[1].legend(fontsize=7, loc="lower right"); axes[1].grid(alpha=.3)

                for c, name in enumerate(cfg.classes):
                    if test_t[:, c].min() == test_t[:, c].max():
                        continue
                    p_c, r_c, _ = precision_recall_curve(test_t[:, c], test_p[:, c])
                    axes[2].plot(r_c, p_c, lw=1.5,
                                 label=f"{name[:14]} ({average_precision_score(test_t[:, c], test_p[:, c]):.2f})")
                axes[2].set_title(f"{cfg_name}: patient PR (macro {m70['auprc']:.3f})")
                axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision")
                axes[2].legend(fontsize=7, loc="lower left"); axes[2].grid(alpha=.3)
                plt.tight_layout()
                fig_path = os.path.join(WORK_DIR, f"curves_{cfg_name}.png")
                plt.savefig(fig_path, dpi=200); plt.close(fig)
                print(f"[SAVE] {fig_path}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---------------- comparison + seed aggregation ----------------
    paper = {
        "Baseline (MedCLIP ERM)": {"recall": 0.4834, "precision": 0.8203, "auc": 0.6021, "auprc": 0.7116},
        "OSLP (tau=20%)": {"recall": 0.4926, "precision": 0.8451, "auc": 0.6083, "auprc": 0.7164},
        "DRW (alpha=95%)": {"recall": 0.6704, "precision": 0.6646, "auc": 0.5703, "auprc": 0.7015},
        "Hybrid (alpha=92.5%)": {"recall": 0.6814, "precision": 0.6500, "auc": 0.5784, "auprc": 0.7259},
    }
    rows = [{"model": k, "recall": v["recall"], "precision": v["precision"], "f1": float("nan"),
             "auc": v["auc"], "auprc": v["auprc"], "source": "paper Table 2"}
            for k, v in paper.items()]
    if trivial_reference:
        for k, v in trivial_reference.items():
            rows.append({"model": f"trivial {k}", "recall": v["recall"], "precision": v["precision"],
                         "f1": v["f1"], "auc": v["auc"], "auprc": v["auprc"],
                         "source": "threshold-free reference"})
    for run_name, res in all_results["runs"].items():
        if "error" in res:
            continue
        for key, tag in (("th_0.70_top3", "th=0.70 top3"), ("th_0.50_top3", "th=0.50 top3"),
                         ("calibrated_top3", "calibrated"), ("th_0.70_maxpool", "th=0.70 max")):
            m = res["test"][key]
            rows.append({"model": f"ours {run_name} ({tag})", "recall": m["recall"],
                         "precision": m["precision"], "f1": m["f1"], "auc": m["auc"],
                         "auprc": m["auprc"], "source": "this run"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(WORK_DIR, "comparison.csv"), index=False)

    # seed aggregate (mean +- std) at the paper operating point
    agg_rows = []
    for cfg_name in specs:
        runs = [r for name, r in all_results["runs"].items()
                if name.startswith(cfg_name + "_s") and "error" not in r]
        if not runs:
            continue
        rec = {"model": cfg_name, "n_seeds": len(runs)}
        for metric in ("recall", "precision", "f1", "auc", "auprc"):
            vals = [r["test"]["th_0.70_top3"][metric] for r in runs]
            rec[f"{metric}_mean"] = float(np.mean(vals))
            rec[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rec["best_epochs"] = [r["meta"]["best_epoch"] for r in runs]
        rec["trainable_params"] = runs[0]["meta"]["trainable_backbone_params"]
        agg_rows.append(rec)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(os.path.join(WORK_DIR, "seed_aggregate.csv"), index=False)
    print("\n[SEED AGGREGATE]\n" + agg.to_string(index=False))

    with open(os.path.join(WORK_DIR, "results.json"), "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"[SAVE] {os.path.join(WORK_DIR, 'results.json')}")

    with open(os.path.join(WORK_DIR, "summary.txt"), "w") as fh:
        fh.write("SPIDER BiomedCLIP benchmark - run summary\n" + "=" * 78 + "\n")
        fh.write(df.to_string(index=False) + "\n\n")
        fh.write("Seed aggregate @ theta=0.70, patient-level top-3 pooling\n")
        fh.write(agg.to_string(index=False) + "\n\n")
        for run_name, res in all_results["runs"].items():
            if "error" in res:
                fh.write(f"{run_name}: FAILED {res['error']}\n")
                continue
            fh.write(f"\n{run_name} per-class @ theta=0.70\n")
            fh.write(pd.DataFrame(res["per_class_th070"]).to_string(index=False) + "\n")
            fh.write(f"\n{run_name} per-class @ calibrated theta\n")
            fh.write(pd.DataFrame(res["per_class_calibrated"]).to_string(index=False) + "\n")
    print("[DONE] artifacts written to", WORK_DIR)


if __name__ == "__main__":
    main()
