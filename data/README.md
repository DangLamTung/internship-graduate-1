# Data: SPIDER

Download from Zenodo record **10159290**:

- `images.zip` — 447 MRI series (.mha), 3.7 GB
- `masks.zip` — segmentation masks, 58 MB
- `radiological_gradings.csv` — 1,520 per-IVD rows

```bash
curl -L -o images.zip https://zenodo.org/api/records/10159290/files/images.zip/content
curl -L -o masks.zip  https://zenodo.org/api/records/10159290/files/masks.zip/content
curl -L -o radiological_gradings.csv https://zenodo.org/api/records/10159290/files/radiological_gradings.csv/content
```

The dataset is not redistributed here. Please cite the original SPIDER paper:

> van der Graaf et al., “Lumbar spine segmentation in MR images: a dataset and a public benchmark,” *Scientific Data*, 11:264, 2024.
