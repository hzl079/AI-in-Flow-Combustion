#!/usr/bin/env bash
# Single-node multi-GPU training.
#   ./run_ddp.sh                # use every visible CUDA device
#   ./run_ddp.sh 4              # use 4 processes
#   ./run_ddp.sh 4 --set train.batch_size=2
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1

if (( $# > 0 )) && [[ "$1" =~ ^[0-9]+$ ]]; then
    nproc="$1"
    shift
else
    nproc="$(python -c 'import torch; print(torch.cuda.device_count())')"
fi
if (( nproc < 1 )); then
    echo "未检测到可用 CUDA 设备；可用 CPU Gloo 验证：torchrun --standalone --nproc_per_node=2 train.py --config configs/quick.yaml --synthetic --device cpu" >&2
    exit 1
fi

args=(--config configs/full.yaml "$@")
echo "构建/检查预处理缓存..." >&2
python -u train.py "${args[@]}" --build-cache
exec torchrun --standalone --nproc_per_node="$nproc" train.py "${args[@]}"
