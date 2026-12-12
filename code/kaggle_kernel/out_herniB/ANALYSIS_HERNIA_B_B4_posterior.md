# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 2829 (T1 1375, T2 1454); có nhãn tầng: 2796. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.595 | 0.354 | 0.358 | 0.720 | 0.428 | 0.709 | 0.762 |
| T2-only max | 0.567 | 0.354 | 0.359 | 0.690 | 0.416 | 0.692 | 0.754 |
| T1-only max | 0.602 | 0.358 | 0.366 | 0.673 | 0.344 | 0.694 | 0.745 |
| mean T1/T2 theo đĩa → max | 0.594 | 0.358 | 0.366 | 0.670 | 0.367 | 0.687 | 0.743 |
| min T1/T2 theo đĩa → max | 0.570 | 0.368 | 0.339 | 0.601 | 0.310 | 0.664 | 0.730 |
| top-2 mean | 0.593 | 0.358 | 0.371 | 0.723 | 0.418 | 0.715 | 0.762 |
| noisy-OR | 0.560 | 0.340 | 0.341 | 0.744 | 0.505 | 0.723 | 0.783 |
| mean | 0.604 | 0.384 | 0.370 | 0.690 | 0.366 | 0.713 | 0.754 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 132 | 0.704 | 0.689 | 0.715 | 0.723 |
| degeneration | 917 | 0.795 | 0.766 | 0.820 | 0.814 |
| narrowing | 1018 | 0.853 | 0.850 | 0.854 | 0.861 |
| spondylolisthesis | 83 | 0.705 | 0.674 | 0.734 | 0.734 |
| modic | 1018 | 0.720 | 0.712 | 0.727 | 0.736 |
| bulging | 1408 | 0.804 | 0.789 | 0.817 | 0.822 |
| endplate | 1253 | 0.695 | 0.690 | 0.700 | 0.715 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 401 | 37 | 0.593 | 0.430 | 0.357 |
| 202 | 401 | 59 | 0.612 | 0.464 | 0.387 |
| 203 | 401 | 22 | 0.624 | 0.362 | 0.274 |
| 204 | 401 | 8 | 0.506 | 0.258 | 0.240 |
| 205 | 401 | 2 | 0.600 | 0.307 | 0.244 |
| 206 | 400 | 2 | 0.940 | 0.407 | 0.227 |
| 207 | 266 | 2 | 0.551 | 0.226 | 0.231 |
| 208 | 100 | 0 | nan | nan | 0.205 |
| 209 | 25 | 0 | nan | nan | 0.232 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 104, T2: 112 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 30/65 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.604** (mean); hiện tại 0.595.
- AUC herniation theo tầng tốt nhất: **0.723**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
