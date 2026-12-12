#!/usr/bin/env python3
"""Local post-processing of the saved patient-level probabilities:
   - 3-seed probability ensembling (free variance reduction, no extra GPU)
   - per-class AUC/AUPRC with bootstrap CI
   - PR/ROC figure for the ensemble
Writes extra_results.json + ensemble_curves.png next to results.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle_kernel", "out")
R = json.load(open(os.path.join(OUT, "results.json")))
CLASSES = R["config"]["classes"]
SEEDS = (42, 43, 44)
N_BOOT = 4000


def load(prefix, seed):
    d = np.load(os.path.join(OUT, f"probs_{prefix}_s{seed}.npz"))
    return d["test_probs"], d["test_targets"], d["test_pids"], d["test_probs_maxpool"]


def macro_metrics(probs, targets, thresholds):
    K = targets.shape[1]
    pred = (probs >= thresholds).astype(int)
    tp = ((targets == 1) & (pred == 1)).sum(0)
    fp = ((targets == 0) & (pred == 1)).sum(0)
    fn = ((targets == 1) & (pred == 0)).sum(0)
    # match sklearn's zero_division=0 convention used inside the Kaggle kernel
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    aucs, auprcs = [], []
    for c in range(K):
        if targets[:, c].min() == targets[:, c].max():
            continue
        aucs.append(roc_auc_score(targets[:, c], probs[:, c]))
        pr, rc, _ = precision_recall_curve(targets[:, c], probs[:, c])
        auprcs.append(auc(rc, pr))
    return {"recall": float(np.mean(rec)), "precision": float(np.mean(prec)),
            "f1": float(np.mean(f1)), "auc": float(np.mean(aucs)),
            "auprc": float(np.mean(auprcs))}


def bootstrap(probs, targets, n_boot=N_BOOT, seed=0):
    rng = np.random.RandomState(seed)
    n = len(targets)
    a, ap = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        p, t = probs[idx], targets[idx]
        aucs, auprcs = [], []
        for c in range(t.shape[1]):
            if t[:, c].min() == t[:, c].max():
                continue
            aucs.append(roc_auc_score(t[:, c], p[:, c]))
            pr, rc, _ = precision_recall_curve(t[:, c], p[:, c])
            auprcs.append(auc(rc, pr))
        a.append(np.mean(aucs))
        ap.append(np.mean(auprcs))
    return {"auc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "auprc_ci95": [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))]}


def paired_delta_ci(probs_a, probs_b, targets, n_boot=N_BOOT, seed=1):
    """Bootstrap CI of the paired AUC difference (same patients resampled for both)."""
    rng = np.random.RandomState(seed)
    n = len(targets)
    deltas = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        t = targets[idx]
        aucs = []
        for p in (probs_a[idx], probs_b[idx]):
            a = []
            for c in range(t.shape[1]):
                if t[:, c].min() == t[:, c].max():
                    continue
                a.append(roc_auc_score(t[:, c], p[:, c]))
            aucs.append(np.mean(a))
        deltas.append(aucs[1] - aucs[0])
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def main():
    out = {"ensemble": {}, "per_seed": {}, "paired_delta_auc_ci95": None}

    # ensure identical patient ordering across seeds
    pids_ref = None
    for prefix in ("A_original", "B_fixed"):
        probs_list, targets_list = [], []
        for s in SEEDS:
            p, t, pids, _ = load(prefix, s)
            if pids_ref is None:
                pids_ref = list(pids)
            assert list(pids) == pids_ref, f"patient order mismatch for {prefix}/{s}"
            probs_list.append(p)
            targets_list.append(t)
            out["per_seed"][f"{prefix}_s{s}"] = {
                "th070": macro_metrics(p, t, np.full(len(CLASSES), 0.70)),
                "th050": macro_metrics(p, t, np.full(len(CLASSES), 0.50)),
            }
        ens = np.mean(probs_list, axis=0)
        out["ensemble"][prefix] = {
            "th070": macro_metrics(ens, targets_list[0], np.full(len(CLASSES), 0.70)),
            "th050": macro_metrics(ens, targets_list[0], np.full(len(CLASSES), 0.50)),
            "bootstrap": bootstrap(ens, targets_list[0]),
            "per_class": [],
            "per_class_diag": [],
        }
        t = targets_list[0]
        pred = (ens >= 0.70).astype(int)
        for c, name in enumerate(CLASSES):
            tp = int(((t[:, c] == 1) & (pred[:, c] == 1)).sum())
            fp = int(((t[:, c] == 0) & (pred[:, c] == 1)).sum())
            tn = int(((t[:, c] == 0) & (pred[:, c] == 0)).sum())
            fn = int(((t[:, c] == 1) & (pred[:, c] == 0)).sum())
            out["ensemble"][prefix]["per_class_diag"].append({
                "class": name, "positives": int(t[:, c].sum()), "tp": tp, "fp": fp,
                "tn": tn, "fn": fn,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            })
        for c, name in enumerate(CLASSES):
            pr, rc, _ = precision_recall_curve(t[:, c], ens[:, c])
            auc_c = roc_auc_score(t[:, c], ens[:, c]) if t[:, c].min() != t[:, c].max() else float("nan")
            out["ensemble"][prefix]["per_class"].append({
                "class": name,
                "prevalence": float(t[:, c].mean()),
                "auc": float(auc_c),
                "auprc": float(auc(rc, pr)),
                "ap": float(average_precision_score(t[:, c], ens[:, c])),
                "mean_prob": float(ens[:, c].mean()),
            })
        np.savez(os.path.join(OUT, f"ensemble_{prefix}.npz"), probs=ens, targets=t,
                 pids=np.array(pids_ref))

    # paired AUC delta (B - A) on the ensemble, with CI
    pa = np.load(os.path.join(OUT, "ensemble_A_original.npz"))
    pb = np.load(os.path.join(OUT, "ensemble_B_fixed.npz"))
    out["paired_delta_auc_ci95"] = paired_delta_ci(pa["probs"], pb["probs"], pa["targets"])
    out["paired_delta_auc_point"] = (out["ensemble"]["B_fixed"]["th070"]["auc"]
                                     - out["ensemble"]["A_original"]["th070"]["auc"])

    with open(os.path.join(OUT, "extra_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    # figure: ensemble ROC + PR for A vs B (macro curves = mean over classes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for prefix, label, color in (("A_original", "A original", "tab:red"),
                                 ("B_fixed", "B repaired", "tab:blue")):
        d = np.load(os.path.join(OUT, f"ensemble_{prefix}.npz"))
        p, t = d["probs"], d["targets"]
        fprs, tprs, precs, recs = [], [], [], []
        for c in range(len(CLASSES)):
            if t[:, c].min() == t[:, c].max():
                continue
            f, r, _ = roc_curve(t[:, c], p[:, c])
            pr, rc, _ = precision_recall_curve(t[:, c], p[:, c])
            fprs.append(f); tprs.append(r); precs.append(pr); recs.append(rc)
        m = out["ensemble"][prefix]["th070"]
        axes[0].plot(np.linspace(0, 1, 200), np.interp(np.linspace(0, 1, 200), fprs[0], tprs[0]),
                     alpha=0)  # keep axes scaled
        axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        for i, (f, r) in enumerate(zip(fprs, tprs)):
            axes[0].plot(f, r, lw=1.0, color=color, alpha=0.55,
                         label=label if i == 0 else None)
        axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        for i, (pr, rc) in enumerate(zip(precs, recs)):
            axes[1].plot(rc, pr, lw=1.0, color=color, alpha=0.55,
                         label=label if i == 0 else None)
        y = 0.97 if prefix == "A_original" else 0.885
        axes[0].text(0.02, y, f"{label}: macro AUC {m['auc']:.3f}", color=color, fontsize=9,
                     va="top", transform=axes[0].transAxes,
                     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
        axes[1].text(0.02, y, f"{label}: macro AUPRC {m['auprc']:.3f}", color=color, fontsize=9,
                     va="top", transform=axes[1].transAxes,
                     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Per-class ROC — 3-seed ensemble")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Per-class PR — 3-seed ensemble")
    for ax in axes:
        ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ensemble_curves.png"), dpi=200)
    plt.close(fig)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
