"""Evaluate autoregressive forecasts on a held-out time interval."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from common import (add_data_args, atomic_write, fill_missing, get_device, load_checkpoint,
                    project_path, resolve_config, validate_checkpoint_keys, write_json)
from data import Normalization, prepare_data
from metrics import rollout_metrics, write_analysis
from model import SwinConvLSTM
from plot import plot_exit_curves, plot_fft, plot_field_triptych, plot_mse_vs_step


def evaluate(config: dict, checkpoint: dict, out_dir: Path) -> dict:
    """Run an autoregressive rollout and write metrics, arrays, plots and analysis.

    Args:
        config: merged run configuration.
        checkpoint: validated checkpoint dictionary.
        out_dir: output directory for all evaluation artifacts.

    Returns:
        The metrics dictionary written to ``out_dir/metrics.json``.
    """
    validate_checkpoint_keys(checkpoint, "评估")
    seq, cfg, evaluation = (config[k] for k in ("data", "train", "eval"))
    trained = fill_missing(checkpoint["config"])
    editable = {"h5", "coord", "dt_seconds", "metadata_verified", "cache"}
    if (config["model"] != trained["model"] or cfg["seed"] != trained["train"]["seed"]
            or any(v != trained["data"][k] for k, v in seq.items() if k not in editable)):
        raise ValueError("评估须沿用 checkpoint 的模型和数据处理配置；--h5 仅用于同一流场文件迁移")
    if (out_dir / "metrics.json").exists():
        raise ValueError(f"评估目录 {out_dir} 已有指标，请用 --out-dir 指定新目录")
    steps, offset = evaluation["rollout_steps"], evaluation["start_offset"]
    if steps < 1 or offset < 0:
        raise ValueError("推演步数需为正，测试段起始偏移不能为负")
    dt = seq["dt_seconds"]
    if dt is not None and (not math.isfinite(dt) or dt <= 0):
        raise ValueError("data.dt_seconds 必须是正的原始采样间隔（秒）")
    device = get_device(cfg["device"], cfg["threads"])
    norm = Normalization.from_dict(checkpoint["norm_stats"])
    data = prepare_data(seq, seed=cfg["seed"], norm=norm)
    spatial = data.frames.shape[-2:]
    if (list(spatial) != checkpoint["spatial_dims"]
            or list(data.frames.shape) != checkpoint["frames_shape"]
            or data.splits != checkpoint["splits"] or data.synthetic != checkpoint["synthetic"]):
        raise ValueError("评估数据的样本数、分辨率、时间划分或合成标记与 checkpoint 不一致")
    windows = data.dataset("test", seq["history"], steps)
    if offset >= len(windows):
        raise ValueError(f"测试段在当前步数下只有 {len(windows)} 个可选起点；"
                         f"请将 --start-offset 设为 0 至 {len(windows) - 1} 或缩短 --steps")
    sample = windows[offset]
    model = SwinConvLSTM(spatial, config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.no_grad():
        forecasts = model.rollout(sample["x"].unsqueeze(0).to(device), steps)[0].cpu().numpy()
    verified = bool(seq["metadata_verified"]) and not data.synthetic
    sample_dt = dt * seq["frame_stride"] if verified and dt is not None else None
    metrics, pred, truth, spectra = rollout_metrics(forecasts, sample["y_future"].numpy(), norm,
                                                    seq["variables"], probe=evaluation["probe"],
                                                    exit_y_index=evaluation["exit_y_index"],
                                                    sample_dt_seconds=sample_dt)
    first_target = sample["start"] + seq["history"]
    indices = np.arange(first_target, first_target + steps)
    metrics.update({
        "source": data.source, "synthetic": data.synthetic, "metadata_verified": verified,
        "sample_dt_seconds": sample_dt, "frame_stride": seq["frame_stride"],
        "channel_order": seq["variables"], "spatial_shape": list(spatial), "extent": data.extent,
        "checkpoint_epoch": checkpoint["epoch"], "use_swin": config["model"]["use_swin"],
        "window": {"test_interval": data.splits["test"], "history_start": sample["start"],
                   "history_frames": seq["history"], "first_target": first_target,
                   "last_target": first_target + steps - 1},
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(out_dir / "predictions.npz",
                 lambda p: np.savez_compressed(str(p), pred=pred, truth=truth,
                                               steps=np.asarray(metrics["steps"]),
                                               variables=np.asarray(seq["variables"]),
                                               sampled_indices=indices,
                                               original_indices=indices * seq["frame_stride"]))
    plot_mse_vs_step(metrics["steps"], metrics["mse_normalized"], out_dir / "mse_vs_step.png")
    for step in sorted({1, steps, *evaluation["plot_steps"]}):
        if 1 <= step <= steps:
            plot_field_triptych(truth[step - 1], pred[step - 1], seq["variables"], data.extent,
                                step, out_dir / f"rollout_fields_step{step}.png", synthetic=data.synthetic)
    plot_exit_curves(metrics["steps"], metrics["exit"], sample_dt,
                     out_dir / "exit_pressure_temperature.png", verified=verified)
    if spectra is not None:
        plot_fft(spectra, out_dir / "period_fft.png")
    atomic_write(out_dir / "analysis.md", lambda p: write_analysis(p, metrics))
    write_json(out_dir / "metrics.json", metrics)
    print(f"预测完成：{steps} 步；来源：{data.source}；首步/末步归一化 MSE："
          f"{metrics['mse_normalized'][0]:.6g}/{metrics['mse_normalized'][-1]:.6g}；{out_dir}", flush=True)
    return metrics


def main() -> None:
    """Parse CLI arguments and evaluate one checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--steps", type=int, help="覆盖 eval.rollout_steps")
    parser.add_argument("--start-offset", type=int, help="测试段起点的采样帧偏移")
    add_data_args(parser)
    args = parser.parse_args()
    try:
        path = args.checkpoint.expanduser().resolve()
        checkpoint = validate_checkpoint_keys(load_checkpoint(path), "评估")
        config = resolve_config(args, base=checkpoint["config"])
        if args.steps is not None:
            config["eval"]["rollout_steps"] = args.steps
        if args.start_offset is not None:
            config["eval"]["start_offset"] = args.start_offset
        out_dir = (path.parent.parent / "eval" if args.out_dir is None
                   else project_path(args.out_dir))
        evaluate(config, checkpoint, out_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"评估失败：{exc}\n")


if __name__ == "__main__":
    main()
