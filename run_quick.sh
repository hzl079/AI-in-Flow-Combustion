#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1

run_dir="runs/quick"
if (( $# > 0 )) && [[ "$1" != -* ]]; then
    run_dir="$1"
    shift
fi

python -u train.py --config configs/quick.yaml "$@" --run-dir "$run_dir" --synthetic --device cpu
python -u evaluate.py --checkpoint "$run_dir/checkpoints/best.pt" --device cpu
