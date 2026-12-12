# Bước A: chẩn đoán herniation (C1, checkpoint last, OOF 216 bệnh nhân)

Crop: 1498 (T1 44, T2 1454); có nhãn tầng: 1489. Prevalence herniation bệnh nhân: 0.30.

## A1. Cách gộp crop → bệnh nhân

| Cách gộp | Hern AUC | Hern AP | Hern P@R0.7 | Spondy AUC | Spondy AP | Macro AUC | Macro AP |
|---|---|---|---|---|---|---|---|
| max (hiện tại) | 0.581 | 0.387 | 0.338 | 0.639 | 0.314 | 0.709 | 0.753 |
| T2-only max | 0.581 | 0.387 | 0.338 | 0.639 | 0.314 | 0.709 | 0.753 |
| T1-only max | 0.581 | 0.387 | 0.338 | 0.639 | 0.314 | 0.709 | 0.753 |
| mean T1/T2 theo đĩa → max | 0.581 | 0.387 | 0.338 | 0.639 | 0.314 | 0.709 | 0.753 |
| min T1/T2 theo đĩa → max | 0.581 | 0.387 | 0.338 | 0.639 | 0.314 | 0.709 | 0.753 |
| top-2 mean | 0.588 | 0.408 | 0.358 | 0.659 | 0.372 | 0.729 | 0.771 |
| noisy-OR | 0.538 | 0.362 | 0.324 | 0.701 | 0.386 | 0.730 | 0.763 |
| mean | 0.545 | 0.360 | 0.327 | 0.688 | 0.327 | 0.713 | 0.748 |

## A2. AUC theo tầng (chỉ crop có nhãn tầng)

| Lớp | n dương (crop) | AUC cả T1+T2 | AUC T1 | AUC T2 | AUC mean T1/T2 cùng đĩa |
|---|---|---|---|---|---|
| herniation | 72 | 0.748 | nan | 0.753 | 0.748 |
| degeneration | 473 | 0.818 | nan | 0.827 | 0.818 |
| narrowing | 543 | 0.855 | 0.724 | 0.860 | 0.855 |
| spondylolisthesis | 42 | 0.772 | nan | 0.770 | 0.772 |
| modic | 513 | 0.721 | nan | 0.726 | 0.721 |
| bulging | 742 | 0.818 | 0.842 | 0.819 | 0.818 |
| endplate | 665 | 0.673 | 0.628 | 0.674 | 0.673 |

## A3. Herniation theo vị trí đĩa (crop có nhãn, T1+T2)

| disc_label | n crop | n dương | AUC | mean p (dương) | mean p (âm) |
|---|---|---|---|---|---|
| 201 | 214 | 21 | 0.568 | 0.514 | 0.480 |
| 202 | 214 | 33 | 0.593 | 0.545 | 0.492 |
| 203 | 214 | 11 | 0.646 | 0.467 | 0.397 |
| 204 | 214 | 4 | 0.754 | 0.403 | 0.334 |
| 205 | 214 | 1 | 0.840 | 0.448 | 0.338 |
| 206 | 213 | 1 | 0.877 | 0.386 | 0.301 |
| 207 | 141 | 1 | 0.714 | 0.336 | 0.299 |
| 208 | 53 | 0 | nan | nan | 0.296 |
| 209 | 12 | 0 | nan | nan | 0.315 |

## A4. Crop nào quyết định điểm herniation của bệnh nhân

Crop max đến từ T1: 6, T2: 210 bệnh nhân. 
Ở 65 bệnh nhân dương, crop max rơi đúng tầng herniation ở 28/65 ca có nhãn tầng.


## Gate A

- AUC herniation bệnh nhân tốt nhất: **0.588** (top-2 mean); hiện tại 0.581.
- AUC herniation theo tầng tốt nhất: **0.753**.
- Ngưỡng: ≥ 0,65 → sửa cách gộp, bỏ bước B; ngược lại → bước B.
- Kết luận tự động: **ĐẠT, sửa cách gộp**
