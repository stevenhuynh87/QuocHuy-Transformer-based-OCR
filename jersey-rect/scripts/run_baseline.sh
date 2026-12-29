#!/usr/bin/env bash
# Chạy và chấm Baseline 1 (chạy từ jersey-rect/, trong env jersey-rect):
#   bash scripts/run_baseline.sh val
#   bash scripts/run_baseline.sh test --confirm-test   # chỉ một lần, sau khi chốt config
#   CONFIG=configs/baseline1_fixed.yaml bash scripts/run_baseline.sh val   # bản sửa lỗi bbox
# Bị ngắt thì chạy lại đúng lệnh cũ: các khâu đã xong được bỏ qua.
set -euo pipefail
split="${1:?Cần split: val hoặc test}"
shift
config="${CONFIG:-configs/baseline1.yaml}"
python -m baselines.koshkina_wrapper --config "$config" --split "$split" "$@"
python -m baselines.score_baseline1 --config "$config" --split "$split"
