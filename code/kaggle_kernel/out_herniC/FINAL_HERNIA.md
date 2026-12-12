# Kết quả cuối: herniation (B1, 2 seed) + mô hình ghép

## 1. Herniation theo seed (OOF 216 bệnh nhân, prevalence 0,30)

| Mô hình | Gộp | AUC | AP | P@R0,7 |
|---|---|---|---|---|
| C1 (tham chiếu) | max | 0.568 | 0.377 | 0.329 |
| B1 seed r0 | max | 0.619 | 0.440 | 0.374 |
| B1 seed r0 | mean | 0.653 | 0.504 | 0.410 |
| B1 seed r1 | max | 0.566 | 0.419 | 0.315 |
| B1 seed r1 | mean | 0.604 | 0.445 | 0.315 |
| B1 ensemble 2 seed | max | 0.579 | 0.414 | 0.331 |
| B1 ensemble 2 seed | mean | 0.634 | 0.478 | 0.371 |

Trung bình 2 seed: max 0.592 ± 0.026; mean 0.628 ± 0.025.
ΔAUC herniation (B1 ensemble mean − C1 max): +0.065, CI 95% bootstrap [-0.026, +0.154], P(Δ≤0) = 0.082.

## 2. Mô hình ghép (herniation từ B1 ensemble gộp mean; 6 lớp còn lại từ C1 gộp max) so với C1

Ngưỡng theo lớp chọn bằng cross-fit trên 5 fold (tối ưu F1 trên 4 fold, áp vào fold còn lại).

| Lớp | AUC C1 | AUC ghép | AP C1 | AP ghép | P / R / F1 C1 | P / R / F1 ghép |
|---|---|---|---|---|---|---|
| herniation | 0.568 | 0.634 | 0.377 | 0.478 | 0.31 / 0.89 / 0.46 | 0.39 / 0.55 / 0.46 |
| degeneration | 0.838 | 0.838 | 0.913 | 0.913 | 0.80 / 0.94 / 0.86 | 0.80 / 0.94 / 0.86 |
| narrowing | 0.765 | 0.765 | 0.966 | 0.966 | 0.89 / 0.98 / 0.93 | 0.89 / 0.98 / 0.93 |
| spondylolisthesis | 0.681 | 0.681 | 0.334 | 0.334 | 0.44 / 0.44 / 0.44 | 0.44 / 0.44 / 0.44 |
| modic | 0.731 | 0.731 | 0.849 | 0.849 | 0.70 / 0.98 / 0.82 | 0.70 / 0.98 / 0.82 |
| bulging | 0.764 | 0.764 | 0.978 | 0.978 | 0.93 / 0.99 / 0.96 | 0.93 / 0.99 / 0.96 |
| endplate | 0.723 | 0.723 | 0.923 | 0.923 | 0.82 / 0.99 / 0.90 | 0.82 / 0.99 / 0.90 |

| Mô hình | Macro AUC | Macro AP | Macro-F1 | P (sample) | R (sample) |
|---|---|---|---|---|---|
| C1 | 0.724 | 0.763 | 0.767 | 0.732 | 0.937 |
| Ghép (khuyến nghị) | 0.734 | 0.777 | 0.766 | 0.774 | 0.914 |
| Baseline toàn dương | – | – | 0.744 | 0.643 | 0.986 |
