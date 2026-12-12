# Anatomical-Level Vision–Language Framework for Multi-Label Lumbar Spine MRI Diagnosis

Code, notebook and report for the internship project **“Chẩn đoán đa nhãn bệnh lý cột sống thắt lưng trên ảnh MRI bằng BiomedCLIP”** (HCMUT, 2026).

**Student:** Đặng Lâm Tùng (2370506) · **Supervisor:** TS. Phan Trọng Nhân

## Results (SPIDER, 216 patients, 5-fold OOF, θ = 0.70)

| Metric | This work | ICCIES 2026 baseline [2] |
|---|---|---|
| AUC | **0.734** [0.699; 0.766] | 0.570 – 0.608 |
| AUPRC (trapezoidal) | **0.774** [0.744; 0.807] | 0.702 – 0.726 |
| Precision / Recall | 0.835 / 0.789 | 0.650 – 0.845 / 0.483 – 0.681 |

The gain comes mainly from anatomical level-wise cropping and level-level labels, not from the text branch (turning it off changes AUC by < 0.005).

## Repository layout

```
code/
  MedClip_TaiLapKetQua.ipynb   # reproduces the main tables from saved OOF predictions (CPU only)
  kaggle_kernel/
    README.md                  # mapping: push_* → report tables
    push_v5/ level2/ bal3/ cvlevel/ imb/ herniA/ herniB/ herniC/
    out_*/                     # saved OOF predictions and JSON results
    tools/                     # table aggregation, bootstrap tests
    legacy/                    # v1 baseline, ablations, normalisation experiment
report/
  BAO_CAO_DangLamTung_2370506.pdf            # full report (Vietnamese, 54 pages)
  AI_STATEMENT.pdf
  latex/                       # LaTeX source and figures
data/README.md                 # where to download SPIDER
```

## Quick start (no GPU)

```bash
pip install -r requirements.txt
cd code
jupyter notebook MedClip_TaiLapKetQua.ipynb
```

Expected output: 216 patients; P/R 0.835/0.789, AUC 0.734 [0.699; 0.766], AUPRC 0.774.

## Reproducing training (Kaggle GPU)

`code/kaggle_kernel/push_*/` are Kaggle script kernels (T4). Each folder has `kernel-metadata.json` and a training script. See `code/kaggle_kernel/README.md` for the run order and the report table each kernel produces. No API key is stored in this repository.

## Data

SPIDER is public: Zenodo record [10159290](https://zenodo.org/records/10159290) (images 3.7 GB, masks 58 MB, radiological gradings). See `data/README.md`.

## Citation

```bibtex
@misc{dang2026spider,
  author = {Dang, Lam Tung},
  title  = {Anatomical-Level Vision-Language Framework for Multi-Label Lumbar Spine MRI Diagnosis},
  year   = {2026},
  note   = {Internship report, Ho Chi Minh City University of Technology (HCMUT)}
}
```

## License

Code: MIT (see `LICENSE`). Report text and figures: © 2026 Đặng Lâm Tùng, all rights reserved.
