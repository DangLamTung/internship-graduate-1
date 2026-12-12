# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 2829 (T1 1375, T2 1454); có nhãn tầng: 2796. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.568 | 0.377 | 0.329 | 0.681 | 0.334 | 0.724 | 0.763 |
| T2-only max | 0.570 | 0.352 | 0.335 | 0.668 | 0.329 | 0.713 | 0.753 |
| T1-only max | 0.562 | 0.405 | 0.318 | 0.620 | 0.287 | 0.712 | 0.756 |
| mean T1/T2 theo đĩa → max | 0.587 | 0.389 | 0.371 | 0.648 | 0.293 | 0.720 | 0.752 |
| min T1/T2 theo đĩa → max | 0.583 | 0.385 | 0.345 | 0.584 | 0.262 | 0.703 | 0.743 |
| top-2 mean | 0.574 | 0.383 | 0.325 | 0.678 | 0.338 | 0.732 | 0.769 |
| noisy-OR | 0.535 | 0.386 | 0.325 | 0.708 | 0.420 | 0.725 | 0.782 |
| mean | 0.566 | 0.403 | 0.356 | 0.650 | 0.358 | 0.720 | 0.765 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 132 | 0.733 | 0.731 | 0.736 | 0.758 |
| degeneration | 917 | 0.810 | 0.793 | 0.825 | 0.824 |
| narrowing | 1018 | 0.856 | 0.855 | 0.858 | 0.863 |
| spondylolisthesis | 83 | 0.699 | 0.679 | 0.718 | 0.719 |
| modic | 1018 | 0.720 | 0.722 | 0.718 | 0.735 |
| bulging | 1408 | 0.825 | 0.823 | 0.827 | 0.840 |
| endplate | 1253 | 0.674 | 0.674 | 0.675 | 0.686 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 401 | 37 | 0.524 | 0.394 | 0.368 |
| 202 | 401 | 59 | 0.644 | 0.470 | 0.377 |
| 203 | 401 | 22 | 0.681 | 0.404 | 0.286 |
| 204 | 401 | 8 | 0.699 | 0.287 | 0.224 |
| 205 | 401 | 2 | 0.682 | 0.294 | 0.225 |
| 206 | 400 | 2 | 0.754 | 0.308 | 0.197 |
| 207 | 266 | 2 | 0.286 | 0.135 | 0.195 |
| 208 | 100 | 0 | nan | nan | 0.188 |
| 209 | 25 | 0 | nan | nan | 0.207 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 89, T2: 127 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 26/64 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.587** (mean T1/T2 theo đĩa → max); hiện tại 0.568.
- AUC herniation theo tầng tốt nhất: **0.758**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
