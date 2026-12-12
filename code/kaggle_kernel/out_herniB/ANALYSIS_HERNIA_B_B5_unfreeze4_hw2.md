# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 2829 (T1 1375, T2 1454); có nhãn tầng: 2796. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.543 | 0.360 | 0.321 | 0.659 | 0.350 | 0.725 | 0.764 |
| T2-only max | 0.549 | 0.336 | 0.340 | 0.656 | 0.328 | 0.717 | 0.754 |
| T1-only max | 0.566 | 0.367 | 0.338 | 0.646 | 0.332 | 0.716 | 0.756 |
| mean T1/T2 theo đĩa → max | 0.566 | 0.347 | 0.340 | 0.645 | 0.330 | 0.727 | 0.757 |
| min T1/T2 theo đĩa → max | 0.586 | 0.353 | 0.357 | 0.641 | 0.312 | 0.726 | 0.750 |
| top-2 mean | 0.552 | 0.354 | 0.338 | 0.671 | 0.348 | 0.733 | 0.766 |
| noisy-OR | 0.539 | 0.369 | 0.320 | 0.702 | 0.392 | 0.730 | 0.775 |
| mean | 0.578 | 0.389 | 0.357 | 0.656 | 0.318 | 0.725 | 0.757 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 132 | 0.712 | 0.725 | 0.701 | 0.736 |
| degeneration | 917 | 0.808 | 0.795 | 0.819 | 0.823 |
| narrowing | 1018 | 0.858 | 0.859 | 0.857 | 0.868 |
| spondylolisthesis | 83 | 0.673 | 0.690 | 0.656 | 0.696 |
| modic | 1018 | 0.702 | 0.698 | 0.705 | 0.714 |
| bulging | 1408 | 0.830 | 0.825 | 0.836 | 0.844 |
| endplate | 1253 | 0.704 | 0.700 | 0.708 | 0.718 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 401 | 37 | 0.574 | 0.361 | 0.292 |
| 202 | 401 | 59 | 0.621 | 0.390 | 0.310 |
| 203 | 401 | 22 | 0.686 | 0.364 | 0.228 |
| 204 | 401 | 8 | 0.514 | 0.181 | 0.174 |
| 205 | 401 | 2 | 0.786 | 0.223 | 0.172 |
| 206 | 400 | 2 | 0.691 | 0.288 | 0.166 |
| 207 | 266 | 2 | 0.418 | 0.129 | 0.162 |
| 208 | 100 | 0 | nan | nan | 0.135 |
| 209 | 25 | 0 | nan | nan | 0.155 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 87, T2: 129 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 25/64 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.586** (min T1/T2 theo đĩa → max); hiện tại 0.543.
- AUC herniation theo tầng tốt nhất: **0.736**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
