#!/usr/bin/env bash
# Chạy và chấm Baseline 1 (chạy từ jersey-rect/, trong env jersey-rect):
#   bash scripts/run_baseline.sh val
#   bash scripts/run_baseline.sh test --confirm-test   # chỉ một lần, sau khi chốt config
# Bị ngắt thì chạy lại đúng lệnh cũ: các khâu đã xong được bỏ qua.
set -euo pipefail
split="${1:?Cần split: val hoặc test}"
shift
python -m baselines.koshkina_wrapper --config configs/baseline1.yaml --split "$split" "$@"
python -m baselines.score_baseline1 --config configs/baseline1.yaml --split "$split"
