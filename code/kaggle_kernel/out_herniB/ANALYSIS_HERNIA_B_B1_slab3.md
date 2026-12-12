# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 8487 (T1 4125, T2 4362); có nhãn tầng: 8388. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.619 | 0.440 | 0.374 | 0.630 | 0.258 | 0.731 | 0.761 |
| T2-only max | 0.626 | 0.426 | 0.414 | 0.649 | 0.302 | 0.727 | 0.758 |
| T1-only max | 0.602 | 0.420 | 0.365 | 0.612 | 0.232 | 0.721 | 0.753 |
| mean T1/T2 theo đĩa → max | 0.636 | 0.449 | 0.386 | 0.601 | 0.256 | 0.715 | 0.753 |
| min T1/T2 theo đĩa → max | 0.602 | 0.411 | 0.343 | 0.538 | 0.217 | 0.683 | 0.734 |
| top-2 mean | 0.621 | 0.451 | 0.366 | 0.659 | 0.297 | 0.738 | 0.769 |
| noisy-OR | 0.601 | 0.429 | 0.338 | 0.690 | 0.305 | 0.577 | 0.694 |
| mean | 0.653 | 0.504 | 0.410 | 0.623 | 0.250 | 0.730 | 0.766 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 396 | 0.681 | 0.689 | 0.674 | 0.762 |
| degeneration | 2751 | 0.775 | 0.753 | 0.794 | 0.837 |
| narrowing | 3054 | 0.825 | 0.818 | 0.830 | 0.875 |
| spondylolisthesis | 249 | 0.616 | 0.620 | 0.613 | 0.720 |
| modic | 3054 | 0.702 | 0.689 | 0.711 | 0.765 |
| bulging | 4224 | 0.811 | 0.804 | 0.818 | 0.859 |
| endplate | 3759 | 0.666 | 0.653 | 0.678 | 0.714 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 1203 | 111 | 0.595 | 0.330 | 0.247 |
| 202 | 1203 | 177 | 0.615 | 0.389 | 0.278 |
| 203 | 1203 | 66 | 0.610 | 0.279 | 0.198 |
| 204 | 1203 | 24 | 0.721 | 0.284 | 0.155 |
| 205 | 1203 | 6 | 0.653 | 0.405 | 0.158 |
| 206 | 1200 | 6 | 0.713 | 0.207 | 0.151 |
| 207 | 798 | 6 | 0.385 | 0.122 | 0.157 |
| 208 | 300 | 0 | nan | nan | 0.151 |
| 209 | 75 | 0 | nan | nan | 0.150 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 95, T2: 121 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 32/64 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.653** (mean); hiện tại 0.619.
- AUC herniation theo tầng tốt nhất: **0.762**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
