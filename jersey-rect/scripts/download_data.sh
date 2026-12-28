#!/usr/bin/env bash
# Tải SoccerNet SN-Jersey-2023 từ Hugging Face, kiểm SHA256 rồi giải nén.
# Dùng: bash scripts/download_data.sh [thư_mục_đích]   (mặc định E:/datasets/SN-Jersey-2023)
# Chạy được trên Git Bash (Windows) và Linux. Cần: curl, sha256sum, unzip hoặc tar.
# Dữ liệu hockey không tải tự động được: phải email xin quyền (xem data/README.md).
set -euo pipefail

DEST="${1:-E:/datasets/SN-Jersey-2023}"
BASE="https://huggingface.co/datasets/SoccerNet/SN-Jersey-2023/resolve/main"
MIN_FREE_GB=12

declare -A SHA=(
  [train]=3af2f15150bac924e9c40d2d01c864ee95da581b1ff13beb3ac38dd6d67972f1
  [test]=113e1186a4cac197193487da3f76ed85c671199a7e0330581ef7c29c7d71f1d9
  [challenge]=f7a1d6250e273d7539e5e3439c6e0e72510a486a91f3c8553434af83c364aceb
)

mkdir -p "$DEST"
cd "$DEST"

free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')
echo "Dung lượng trống: ${free_gb} GB (cần ít nhất ${MIN_FREE_GB} GB)"
if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "Không đủ dung lượng, dừng." >&2
  exit 1
fi

for split in train test challenge; do
  zip="${split}.zip"
  if [ -f "$zip" ] && echo "${SHA[$split]}  $zip" | sha256sum -c --status; then
    echo "$zip đã có và đúng checksum, bỏ qua tải."
  else
    echo "Tải $zip ..."
    curl -L --fail -C - -o "$zip" "$BASE/$zip"
    echo "${SHA[$split]}  $zip" | sha256sum -c
  fi

  if [ -d "$split/images" ]; then
    echo "$split/ đã giải nén, bỏ qua."
  else
    echo "Giải nén $zip ..."
    if command -v unzip >/dev/null; then unzip -q "$zip"; else tar -xf "$zip"; fi
  fi
done

echo "Xong. Dữ liệu ở: $DEST"
