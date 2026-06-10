#!/usr/bin/env bash
# Clone the SemEval-2026 Task 12 dataset into ./data/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data"
cd "$ROOT/data"
if [ -d "semeval2026-task12-dataset/.git" ]; then
  echo "Dataset already present — pulling latest..."
  cd semeval2026-task12-dataset && git pull
else
  git clone https://github.com/sooo66/semeval2026-task12-dataset.git
fi
echo "Done. Files under $ROOT/data/semeval2026-task12-dataset/"
