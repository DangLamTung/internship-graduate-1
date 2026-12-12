# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 8487 (T1 4125, T2 4362); có nhãn tầng: 8388. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.566 | 0.419 | 0.315 | 0.595 | 0.227 | 0.728 | 0.757 |
| T2-only max | 0.590 | 0.438 | 0.321 | 0.592 | 0.220 | 0.713 | 0.750 |
| T1-only max | 0.551 | 0.376 | 0.321 | 0.606 | 0.233 | 0.732 | 0.751 |
| mean T1/T2 theo đĩa → max | 0.575 | 0.403 | 0.346 | 0.600 | 0.248 | 0.723 | 0.752 |
| min T1/T2 theo đĩa → max | 0.514 | 0.343 | 0.320 | 0.549 | 0.226 | 0.689 | 0.734 |
| top-2 mean | 0.573 | 0.438 | 0.313 | 0.620 | 0.236 | 0.741 | 0.766 |
| noisy-OR | 0.551 | 0.378 | 0.319 | 0.682 | 0.275 | 0.566 | 0.682 |
| mean | 0.604 | 0.445 | 0.315 | 0.602 | 0.228 | 0.731 | 0.755 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 396 | 0.669 | 0.671 | 0.667 | 0.760 |
| degeneration | 2751 | 0.782 | 0.768 | 0.794 | 0.843 |
| narrowing | 3054 | 0.823 | 0.819 | 0.826 | 0.873 |
| spondylolisthesis | 249 | 0.618 | 0.619 | 0.617 | 0.722 |
| modic | 3054 | 0.700 | 0.690 | 0.708 | 0.759 |
| bulging | 4224 | 0.814 | 0.803 | 0.824 | 0.863 |
| endplate | 3759 | 0.663 | 0.656 | 0.670 | 0.703 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 1203 | 111 | 0.560 | 0.312 | 0.251 |
| 202 | 1203 | 177 | 0.620 | 0.398 | 0.285 |
| 203 | 1203 | 66 | 0.612 | 0.266 | 0.195 |
| 204 | 1203 | 24 | 0.554 | 0.199 | 0.162 |
| 205 | 1203 | 6 | 0.601 | 0.399 | 0.157 |
| 206 | 1200 | 6 | 0.625 | 0.172 | 0.145 |
| 207 | 798 | 6 | 0.383 | 0.118 | 0.154 |
| 208 | 300 | 0 | nan | nan | 0.151 |
| 209 | 75 | 0 | nan | nan | 0.146 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 94, T2: 122 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 29/64 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.604** (mean); hiện tại 0.566.
- AUC herniation theo tầng tốt nhất: **0.760**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
