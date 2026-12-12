# Mã nguồn thực nghiệm — SPIDER × BiomedCLIP

Mã huấn luyện và dự đoán OOF dùng cho báo cáo "Pipeline thị giác có định vị giải phẫu
trên nền BiomedCLIP cho chẩn đoán đa nhãn bệnh lý cột sống thắt lưng".

Mỗi thư mục `push_*` là một kernel Kaggle dạng script (`kernel-metadata.json` +
`train_*.py`), chạy trên 1 GPU T4. Thư mục `out_*` cùng hậu tố chứa dự đoán và
kết quả JSON của kernel đó; các script trong `tools/` và notebook chỉ đọc `out_*`,
không cần GPU.

## Cấu trúc

| Thư mục | Nội dung | Kết quả trong báo cáo |
|---|---|---|
| `push_v5/` | Nhãn bệnh nhân (R1), 3 seed | Bảng 4.5 (v4 0,780), Bảng 4.6 |
| `push_level2/` | Nhãn từng đĩa, 3 seed + learning curve | Bảng 4.5 (v5 0,813), Bảng 4.10 |
| `push_bal3/` | Nhãn từng đĩa + lấy mẫu cân bằng, 3 seed | Bảng 4.5 (v6 0,782), Phụ lục A |
| `push_cvlevel/` | Đánh giá chéo 5-fold + bỏ trọng số bệnh hiếm | Bảng 4.6, 4.7 |
| `push_imb/` | Sáu cách xử lý mất cân bằng C0–C5 | Bảng 4.11, Hình B.1 |
| `push_herniA/` | Phân tích nguyên nhân `disc_herniation` | Bảng 4.12 |
| `push_herniB/` | Bốn phương án cải thiện + hai seed | Bảng 4.13, 4.14 |
| `push_herniC/` | Seed thứ hai của *Thêm lát hai bên* | Bảng 4.14 |
| `out*/` | Dự đoán OOF (`.npz`), kết quả (`.json`) | Đầu vào của notebook |
| `tools/` | Script tổng hợp số liệu từ `out_*` | Bảng so sánh, kiểm định |
| `legacy/` | Script v1, ablation và thí nghiệm chuẩn hoá (âm) | Bảng 4.5 (v1–v3), 4.9 |

## Chạy lại

1. Cài phụ thuộc trong kernel: `open_clip_torch`, `timm`, `SimpleITK`, `scikit-learn`,
   `pandas`, `numpy`, `matplotlib`.
2. Tải SPIDER (Zenodo record 10159290) và BiomedCLIP
   (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`); script tự tải trong kernel.
3. Đặt `KAGGLE_CONFIG_DIR` trỏ tới thư mục chứa `kaggle.json`/access token (không commit),
   rồi: `./kaggle.sh kernels push -p push_v5` (tương tự cho các thư mục còn lại).
4. Tổng hợp lại bảng: chạy `tools/final_hernia.py`, `tools/paper_protocol.py`, hoặc
   notebook `MedClip_TaiLapKetQua.ipynb` (không cần GPU).

## Ghi chú

- Không có khóa API trong thư mục này; `kaggle.sh` chỉ là wrapper gọi Kaggle CLI.
- Các kernel cài thư viện bản mới nhất lúc chạy; muốn tái lập chính xác nên cố định phiên bản.
- `out_confirm/` là lần chạy lại seed 42 để kiểm tra tái lập (khớp tuyệt đối).
