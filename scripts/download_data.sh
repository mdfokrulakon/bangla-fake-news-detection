#!/usr/bin/env bash
# Needs a Kaggle API token at ~/.kaggle/kaggle.json
set -euo pipefail
kaggle datasets download -d cryptexcode/banfakenews -p data/raw --unzip
ls -lh data/raw
