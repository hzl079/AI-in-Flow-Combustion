"""Configuration and run utilities shared by training and evaluation."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = {
    "data": {
        "h5": "RDE_data_H2.h5", "coord": "RDE_data_H2_coordinate.h5",
        "dataset_key": None, "layout": "auto", "variable_keys": None,
        "variables": ["rho", "u", "v", "p", "T"], "spatial": None,
        "frame_stride": 1, "downsample": [2, 2], "split": [0.8, 0.1, 0.1],
        "history": 4, "pred_len": 3, "window_stride": 1, "chunk_frames": 8,
        "dt_seconds": None, "metadata_verified": False,
        "synthetic": False, "synthetic_frames": 240, "synthetic_shape": [64, 352],
        "cache": None,
    },
    "model": {
        "use_swin": True, "features": 32, "patch_size": 4, "window_size": 4,
        "heads": [4, 8], "hidden_channels": [32, 32], "norm": "channel",
    },
    "loss": {"roll_weight": 0.5, "roll_steps": 3, "physics_weight": 0.0,
             "dx": None, "dy": None},
    "train": {
        "run_dir": "runs/full", "device": "auto", "seed": 42, "threads": 4,
        "epochs": 300, "batch_size": 1, "workers": 0, "limit_batches": None,
        "lr": 1e-4, "weight_decay": 1e-4, "clip_grad": 1.0,
        "warmup_epochs": 5, "amp": True,
    },
    "eval": {"rollout_steps": 50, "start_offset": 0, "plot_steps": [1, 5, 10, 25, 50],
             "exit_y_index": -1, "probe": None},
}


def project_path(path: str | Path) -> Path:
    """Resolve a config path against the project root."""
    return ROOT / Path(path).expanduser()


def merge_config(base: dict, patch: dict, prefix: str = "") -> dict:
    """Recursively apply a validated config patch into ``base``.

    Args:
        base: dictionary being merged into (mutated in place).
        patch: nested config values to apply.
        prefix: dotted path used in error messages.

    Returns:
        The merged ``base`` mapping.
    """
    if not isinstance(patch, dict):
        raise ValueError(f"{prefix or '配置'} 必须是 YAML mapping")
    for key, value in patch.items():
        if key not in base:
            raise ValueError(f"未知配置项 {prefix}{key}")
        if isinstance(base[key], dict):
            merge_config(base[key], value, f"{prefix}{key}.")
        else:
            base[key] = value
    return base


def fill_missing(config: dict, defaults: dict = DEFAULT_CONFIG) -> dict:
    """Add keys introduced after a checkpoint was written, recursively.

    Args:
        config: configuration loaded from a checkpoint or user input.
        defaults: full default configuration used to fill missing keys.

    Returns:
        A deep copy of ``config`` with every missing key filled in.
    """
    result = deepcopy(config)
    for key, value in defaults.items():
        if key not in result:
            result[key] = deepcopy(value)
        elif isinstance(value, dict) and isinstance(result[key], dict):
            result[key] = fill_missing(result[key], value)
    return result


# Cache location affects where data is read from, not what the samples contain.
RUNTIME_DATA_KEYS = frozenset({"cache"})


def data_semantics(data: dict) -> dict:
    """Return the data settings that determine the samples themselves."""
    return {key: value for key, value in data.items() if key not in RUNTIME_DATA_KEYS}


def add_data_args(parser: argparse.ArgumentParser) -> None:
    """Attach the shared data, device and override CLI flags to ``parser``."""
    data_input = parser.add_mutually_exclusive_group()
    data_input.add_argument("--h5", type=Path, help="时序流场 HDF5 文件（不是坐标文件）")
    data_input.add_argument("--synthetic", action="store_true", help="仅用合成序列验证流程")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="SECTION.KEY=VALUE", help="覆盖 YAML 配置项，可重复")


def resolve_config(args: argparse.Namespace, *, base: dict | None = None) -> dict:
    """Merge defaults, an optional checkpoint base, YAML and CLI overrides.

    Args:
        args: parsed CLI arguments (config, h5, synthetic, device, set).
        base: optional configuration (e.g. from a checkpoint) merged first.

    Returns:
        The merged configuration dictionary.
    """
    config = deepcopy(DEFAULT_CONFIG)
    if base is not None:
        merge_config(config, base)
    if getattr(args, "config", None) is not None:
        with args.config.open(encoding="utf-8") as stream:
            merge_config(config, yaml.safe_load(stream))
    for override in args.overrides:
        key, sep, raw = override.partition("=")
        parts = key.split(".")
        if not sep or len(parts) != 2 or not raw.strip():
            raise ValueError(f"配置覆盖应为 SECTION.KEY=VALUE，收到 {override!r}")
        merge_config(config, {parts[0]: {parts[1]: yaml.safe_load(raw)}})
    if args.h5 is not None:
        config["data"].update(h5=str(args.h5.expanduser().resolve()), synthetic=False)
    if args.synthetic:
        config["data"]["synthetic"] = True
    if args.device:
        config["train"]["device"] = args.device
    return config


def get_device(name: str, threads: int, local_rank: int = 0) -> torch.device:
    """Resolve the compute device and bind the CUDA local rank or CPU threads.

    Args:
        name: ``auto``, ``cpu`` or ``cuda``.
        threads: CPU thread count used on CPU devices.
        local_rank: CUDA device index used when the device is a GPU.
    """
    if name not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"设备必须是 auto、cpu 或 cuda，收到 {name!r}")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 不可用 CUDA。可用 --device cpu 验证小配置。")
    use_cuda = name == "cuda" or (name == "auto" and torch.cuda.is_available())
    if use_cuda:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(threads)
    return device


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_write(path: Path, writer) -> None:
    """Write a file via a per-process temporary file, then replace atomically.

    Args:
        path: final destination path.
        writer: callable accepting the temporary path and writing it.
    """
    pending = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        for stale in path.parent.glob(f"{path.stem}.*.tmp{path.suffix}"):
            if stale != pending:
                stale.unlink(missing_ok=True)
        writer(pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as stable, non-NaN JSON to ``path`` atomically.

    Args:
        path: destination file.
        payload: JSON-serializable mapping.
    """
    def write(pending: Path) -> None:
        pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")

    atomic_write(path, write)


def grid_to_extent(grid, height: int, width: int) -> tuple:
    """Map an optional (2, H, W) grid to an ``imshow`` extent.

    Args:
        grid: ``(2, H, W)`` coordinate grid, or None for pixel coordinates.
        height: spatial height of the field.
        width: spatial width of the field.

    Returns:
        ``(xmin, xmax, ymin, ymax)`` used by matplotlib.
    """
    if grid is None:
        return (-0.5, width - 0.5, -0.5, height - 0.5)
    return (float(grid[0].min()), float(grid[0].max()),
            float(grid[1].min()), float(grid[1].max()))


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint dictionary onto the CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


# scaler_state is optional so checkpoints written by older versions still load.
CHECKPOINT_REQUIRED_KEYS = frozenset({
    "config", "epoch", "model_state", "optimizer_state", "scheduler_state",
    "norm_stats", "frames_shape", "spatial_dims", "splits", "source", "synthetic",
})


def validate_checkpoint_keys(checkpoint: dict, what: str) -> dict:
    """Return ``checkpoint`` only if every required top-level key is present.

    Args:
        checkpoint: dictionary loaded from a checkpoint file.
        what: description used in the error message (e.g. "续训" or "评估").

    Returns:
        The validated checkpoint dictionary.
    """
    missing = CHECKPOINT_REQUIRED_KEYS - checkpoint.keys()
    if missing:
        raise ValueError(f"{what}使用的 checkpoint 缺少必要键 {sorted(missing)}；"
                         "它不是本工程的训练产物或版本过旧")
    return checkpoint
