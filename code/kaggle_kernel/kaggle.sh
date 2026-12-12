#!/usr/bin/env bash
# Wrapper gọi Kaggle CLI. Cần: pip install kaggle, và KAGGLE_CONFIG_DIR
# trỏ tới thư mục chứa kaggle.json (hoặc KAGGLE_API_TOKEN).
set -euo pipefail
exec kaggle "$@"
