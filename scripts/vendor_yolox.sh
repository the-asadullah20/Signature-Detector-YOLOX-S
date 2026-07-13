#!/usr/bin/env bash
set -euo pipefail

# Vendors the YOLOX library (Apache-2.0) by downloading GitHub's zip archive of the
# commit pinned in VENDOR_VERSION -- via curl+unzip, never `git clone`, so this
# repo's git history never mixes with YOLOX's. Re-run after bumping VENDOR_VERSION.
#
# CPU-only GitHub Actions runners crash on two unconditional torch.cuda.* calls in
# upstream's coco_evaluator.py and data_prefetcher.py. patches/yolox/ holds full,
# hand-patched replacements for those two files; this script overwrites the freshly
# vendored copies with them after extraction. See VENDOR_VERSION for the bump procedure.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHA="$(head -n 1 "$PROJECT_ROOT/VENDOR_VERSION" | tr -d '[:space:]')"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "Vendoring YOLOX @ ${SHA} into ${PROJECT_ROOT}/yolox ..."

curl -sSL "https://github.com/Megvii-BaseDetection/YOLOX/archive/${SHA}.zip" -o "$WORK_DIR/yolox.zip"
# Only extract the yolox/ package itself -- the rest of the upstream repo (demo/,
# tools/, tests/, docs/...) is irrelevant here and, on case-insensitive filesystems,
# some of its demo assets collide by filename and would abort the unzip.
unzip -q "$WORK_DIR/yolox.zip" "YOLOX-${SHA}/yolox/*" -d "$WORK_DIR/extracted"

rm -rf "$PROJECT_ROOT/yolox"
cp -R "$WORK_DIR/extracted/YOLOX-${SHA}/yolox" "$PROJECT_ROOT/yolox"

# Reapply the CPU-only patch on top of the fresh vendor.
cp "$PROJECT_ROOT/patches/yolox/evaluators/coco_evaluator.py" "$PROJECT_ROOT/yolox/evaluators/coco_evaluator.py"
cp "$PROJECT_ROOT/patches/yolox/data/data_prefetcher.py" "$PROJECT_ROOT/yolox/data/data_prefetcher.py"

echo "Vendored YOLOX @ ${SHA} with CPU patch applied."
