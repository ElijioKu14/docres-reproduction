#!/usr/bin/env bash
# Set up the upstream DocRes code next to this repository's tools:
#   1. clone DocRes at the commit we tested,
#   2. apply our small compatibility patch (NumPy >= 1.24, scikit-image >= 0.19),
#   3. keep a copy of the authors' sample outputs (used by tools/compare_reference.py),
#   4. download the official weights (about 0.9 GB).
# Run from anywhere:  bash scripts/setup_docres.sh      (set SKIP_WEIGHTS=1 to skip step 4)
set -euo pipefail
cd "$(dirname "$0")/.."

COMMIT=d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560
PATCH="$PWD/patches/docres-compat.diff"

if [ ! -d DocRes/.git ]; then
  git clone https://github.com/ZZZHANG-jx/DocRes DocRes
fi
git -C DocRes checkout -q "$COMMIT"

if git -C DocRes apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "Compatibility patch already applied."
else
  git -C DocRes apply --whitespace=nowarn "$PATCH"
  echo "Applied patches/docres-compat.diff."
fi

mkdir -p results/00_author_reference
cp -n DocRes/restorted/* results/00_author_reference/ 2>/dev/null || true
echo "Authors' sample outputs copied to results/00_author_reference/."

if [ "${SKIP_WEIGHTS:-0}" != "1" ]; then
  python tools/download_weights.py
fi
echo "Done."
