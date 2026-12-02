#!/usr/bin/env bash
# One-command Colab pipeline.
#
#   bash run_colab.sh
#   bash run_colab.sh /content/drive/MyDrive/DeIT /content/drive/MyDrive/DeIT/results
#
# 1. extracts datasets from archives (if needed)
# 2. verifies label maps + dataset layout
# 3. evaluates mini-ImageNet, CIFAR-10, CIFAR-100
# 4. evaluates Tiny-ImageNet-C (resumable)
# 5. writes summary.md / summary.json / charts
set -euo pipefail

cd "$(dirname "$0")"

SOURCE="${1:-/content/drive/MyDrive/DeIT}"
RESULTS="${2:-/content/drive/MyDrive/DeIT/results}"

echo "=== setup ==="
python setup_colab.py --source "$SOURCE" --results "$RESULTS"

echo "=== verify ==="
python zsl.py verify --results "$RESULTS"

echo "=== clean sets ==="
python zsl.py clean --dataset all --results "$RESULTS"

echo "=== Tiny-ImageNet-C (resumable) ==="
python zsl.py tiny-c --resume --results "$RESULTS"

echo "=== summary + charts ==="
python zsl.py summary --results "$RESULTS"

echo
echo "Done. Results: $RESULTS"
