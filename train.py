"""Train the five-channel model on one device or with torchrun/DDP."""

import argparse
from datetime import timedelta
from itertools import islice
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from common import (add_data_args, atomic_write, data_semantics, fill_missing, get_device,
                    load_checkpoint, project_path, resolve_config, set_seed,
                    validate_checkpoint_keys, write_json)
from data import Normalization, SequenceData, assert_cache_ready, prepare_data
from losses import ForecastLoss
from model import SwinConvLSTM
from plot import plot_loss_curve


def setup_distributed(device) -> tuple:
    """Initialize the single-node process group, or report a single process.

    Returns:
        ``(rank, world_size, distributed)``; without torchrun, ``(0, 1, False)``.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, False
    if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
        raise RuntimeError("检测到 WORLD_SIZE 但缺少 RANK/LOCAL_RANK，请用 torchrun 启动")
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo",
                            timeout=timedelta(minutes=30))
    return int(os.environ["RANK"]), world, True


def global_mean(loss_sum: float, count: int, device, distributed: bool) -> float:
    """Return the per-sample mean, all-reduced across ranks when distributed.

    Args:
        loss_sum: sum of unweighted losses on this rank.
        count: number of samples contributing to ``loss_sum``.
        device: device for the reduction tensor.
        distributed: whether to all-reduce across the process group.
    """
    if not distributed:
        return loss_sum / count
    totals = torch.tensor([loss_sum, count], dtype=torch.float64, device=device)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return (totals[0] / totals[1]).item()


def run_epoch(model, loader, loss_fn, device, limit, *, amp=False, optimizer=None,
              scaler=None, clip_grad=None) -> tuple:
    """Run one pass over ``limit`` batches; return ``(loss_sum, samples)``.

    Args:
        model: model (optionally DDP-wrapped) being trained or validated.
        loader: data loader to iterate.
        loss_fn: objective callable accepting ``(model, x, y, y_future)``.
        device: compute device.
        limit: maximum batches to consume, or None for all.
        amp: enable mixed precision.
        optimizer: when set, run a training step; otherwise validate.
        scaler: GradScaler used for AMP training.
        clip_grad: max gradient norm for clipping.
    """
    training = optimizer is not None
    model.train(training)
    loss_sum, samples = 0.0, 0
    for batch in islice(loader, limit):
        x, y, y_future = (batch[k].to(device, non_blocking=True) for k in ("x", "y", "y_future"))
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
            loss = loss_fn(model, x, y, y_future)
        if not torch.isfinite(loss.detach()).item():
            raise RuntimeError(f"{'训练' if training else '验证'}出现 NaN/Inf 损失；"
                               f"采样帧起始索引 {batch['start'].tolist()}")
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, error_if_nonfinite=not amp)
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.detach().item() * x.shape[0]
        samples += x.shape[0]
    return loss_sum, samples


def lr_schedule(epochs: int, warmup: int) -> object:
    """Return an epoch-to-LR multiplier: linear warmup then cosine decay.

    Args:
        epochs: total training epochs.
        warmup: epochs of linear warmup (clamped by the caller).
    """
    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = min(1.0, (epoch - warmup) / max(1, epochs - warmup - 1))
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    return factor


def save_checkpoint(path: Path, state: dict) -> None:
    """Atomically write a checkpoint via a per-process temporary file.

    Args:
        path: final checkpoint path.
        state: dictionary to serialize with ``torch.save``.
    """
    atomic_write(path, lambda pending: torch.save(state, pending))


def validate_resume(config: dict, checkpoint: dict) -> dict:
    """Ensure a checkpoint is structurally valid and compatible for resuming.

    Args:
        config: merged configuration for the run being started.
        checkpoint: dictionary loaded from ``last.pt``.

    Returns:
        The checkpoint configuration with missing keys filled in.
    """
    validate_checkpoint_keys(checkpoint, "续训")
    initial = fill_missing(checkpoint["config"])
    cfg = config["train"]
    if (any(config[k] != initial[k] for k in ("model", "loss"))
            or data_semantics(config["data"]) != data_semantics(initial["data"])
            or any(cfg[k] != initial["train"][k]
                   for k in ("seed", "lr", "weight_decay", "warmup_epochs"))):
        raise ValueError("续训不能改变数据、模型、损失、随机种子或优化器和 warmup 基础配置")
    if checkpoint["epoch"] >= cfg["epochs"]:
        raise ValueError(f"已完成 {checkpoint['epoch']} 个 epoch；将 train.epochs 设得更大以继续")
    return initial


def build_cache(config: dict) -> SequenceData:
    """Build the real-data preprocessing cache and return the prepared data."""
    seq = config["data"]
    if seq["synthetic"]:
        raise ValueError("合成数据不需要缓存")
    if not seq["cache"]:
        raise ValueError("请设置 data.cache，例如 cache/rde_128x704.npy")
    return prepare_data(seq, seed=config["train"]["seed"], rebuild_cache=True)


def train(config: dict, *, resume=None, save_synthetic=None) -> Path:
    """Run the training loop on one device or across torchrun/DDP ranks.

    Args:
        config: merged run configuration.
        resume: optional path to the ``last.pt`` checkpoint to continue from.
        save_synthetic: optional HDF5 path to export a synthetic fixture.
    """
    cfg, seq = config["train"], config["data"]
    limit, epochs = cfg["limit_batches"], cfg["epochs"]
    if (min(epochs, cfg["batch_size"], cfg["threads"]) < 1
            or min(cfg["workers"], cfg["warmup_epochs"]) < 0 or (limit is not None and limit < 1)
            or not math.isfinite(cfg["clip_grad"]) or cfg["clip_grad"] <= 0):
        raise ValueError("检查批大小、线程数、epoch、限批次、warmup 和梯度裁剪配置")
    run_dir = project_path(cfg["run_dir"])
    checkpoints = run_dir / "checkpoints"
    last, best = checkpoints / "last.pt", checkpoints / "best.pt"
    checkpoint = None
    initial = None
    if resume is not None:
        if resume.expanduser().resolve() != last.resolve():
            raise ValueError("请从目标运行目录的 checkpoints/last.pt 续训，与 train.run_dir 保持一致")
        checkpoint = load_checkpoint(resume.expanduser())
        initial = validate_resume(config, checkpoint)
    elif last.exists() or best.exists():
        raise ValueError(f"{run_dir} 已有 checkpoint；请续训或通过 train.run_dir 指定一个新目录")

    device = get_device(cfg["device"], cfg["threads"], int(os.environ.get("LOCAL_RANK", "0")))
    rank, world, distributed = setup_distributed(device)
    try:
        if distributed:
            torch.set_num_threads(max(1, cfg["threads"] // world))
            if save_synthetic is not None:
                raise ValueError("多进程训练不支持 --save-synthetic；请先单进程生成数据")
            if not seq["synthetic"]:
                if not seq["cache"]:
                    raise ValueError("多卡训练真实数据需要预处理缓存；先运行 "
                                     "python train.py --config <cfg> --build-cache")
                assert_cache_ready(project_path(seq["cache"]))
        amp = bool(cfg["amp"] and device.type == "cuda")
        set_seed(cfg["seed"])
        norm = None if checkpoint is None else Normalization.from_dict(checkpoint["norm_stats"])
        data = prepare_data(seq, seed=cfg["seed"], norm=norm, save_synthetic=save_synthetic)
        spatial = data.frames.shape[-2:]
        if checkpoint is not None and (tuple(checkpoint["frames_shape"]) != data.frames.shape
                                       or checkpoint["synthetic"] != data.synthetic):
            raise ValueError("续训数据的帧数、分辨率或合成标记与 checkpoint 不一致")
        datasets = {name: data.dataset(name, seq["history"], seq["pred_len"], seq["window_stride"])
                    for name in ("train", "val")}
        samplers = {}
        if distributed:
            samplers = {name: DistributedSampler(ds, num_replicas=world, rank=rank,
                                                 shuffle=name == "train", seed=cfg["seed"],
                                                 drop_last=False)
                        for name, ds in datasets.items()}
        loaders = {}
        for name, ds in datasets.items():
            loaders[name] = DataLoader(
                ds, batch_size=cfg["batch_size"], shuffle=name == "train" and not distributed,
                sampler=samplers.get(name), num_workers=cfg["workers"],
                pin_memory=device.type == "cuda",
                generator=None if distributed else torch.Generator().manual_seed(cfg["seed"]))
        if rank == 0:
            padding = math.ceil(len(datasets["val"]) / world) * world - len(datasets["val"]) \
                if distributed else 0
            print(f"训练设备：{device}；进程：{world}；AMP：{amp}；来源：{data.source}；"
                  f"形状：{data.frames.shape}；窗口 train={len(datasets['train'])}, "
                  f"val={len(datasets['val'])}；每卡批大小={cfg['batch_size']}"
                  + (f"；验证补齐 {padding} 个样本" if padding else ""), flush=True)
        model = SwinConvLSTM(spatial, config["model"]).to(device)
        loss_fn = ForecastLoss(config["loss"], seq, data.norm, synthetic=data.synthetic).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        factor = lr_schedule(epochs, min(epochs, cfg["warmup_epochs"]))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        start_epoch, best_val, history = 0, math.inf, []
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            if amp and checkpoint.get("scaler_state"):
                scaler.load_state_dict(checkpoint["scaler_state"])
            start_epoch = checkpoint["epoch"]
            best_val = checkpoint.get("best_val", math.inf)
            history = checkpoint.get("history", [])
            if epochs != initial["train"]["epochs"]:
                for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                    group["lr"] = base_lr * factor(start_epoch)
        if distributed:
            model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                        find_unused_parameters=False)

        checkpoints.mkdir(parents=True, exist_ok=True)
        for epoch in range(start_epoch, epochs):
            lr = optimizer.param_groups[0]["lr"]
            if distributed:
                samplers["train"].set_epoch(epoch)
            else:
                loaders["train"].generator.manual_seed(cfg["seed"] + epoch)
            train_sum, train_count = run_epoch(
                model, loaders["train"], loss_fn, device, limit, amp=amp,
                optimizer=optimizer, scaler=scaler, clip_grad=cfg["clip_grad"])
            train_loss = global_mean(train_sum, train_count, device, distributed)
            val_sum, val_count = run_epoch(model, loaders["val"], loss_fn, device, limit, amp=amp)
            val_loss = global_mean(val_sum, val_count, device, distributed)
            scheduler.step()
            improved = val_loss < best_val
            best_val = min(val_loss, best_val)
            history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                            "lr": lr})
            if rank == 0:
                module = model.module if isinstance(model, DDP) else model
                state = {
                    "model_state": module.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                    "epoch": epoch + 1, "best_val": best_val, "history": history, "config": config,
                    "norm_stats": data.norm.as_dict(), "frames_shape": list(data.frames.shape),
                    "spatial_dims": list(spatial), "splits": data.splits, "source": data.source,
                    "synthetic": data.synthetic,
                }
                if improved:
                    save_checkpoint(best, state)
                save_checkpoint(last, state)
                write_json(run_dir / "train_log.json", history)
                print(f"epoch {epoch + 1:>3}/{epochs}  train={train_loss:.6g}  val={val_loss:.6g}  "
                      f"lr={lr:.3g}{'  [best]' if improved else ''}", flush=True)
            if distributed:
                dist.barrier()
        if rank == 0:
            plot_loss_curve(history, run_dir / "loss_curve.png")
        if distributed:
            dist.barrier()
        return run_dir
    except BaseException:
        if distributed and dist.is_initialized() and hasattr(dist, "abort"):
            dist.abort()
        raise
    finally:
        if distributed and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as exc:
                print(f"destroy_process_group 失败：{exc}", flush=True)


def main() -> None:
    """Parse CLI arguments and run cache build, training or resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path, help="覆盖训练输出目录")
    parser.add_argument("--resume", type=Path, help="继续目标运行目录的 checkpoints/last.pt")
    parser.add_argument("--save-synthetic", type=Path, help="将合成测试序列另存为新 HDF5 文件")
    parser.add_argument("--limit-batches", type=int, help="每卡每轮训练和验证的批次数上限")
    parser.add_argument("--build-cache", action="store_true", help="只构建真实数据缓存后退出")
    add_data_args(parser)
    args = parser.parse_args()
    try:
        if args.build_cache:
            config = resolve_config(args)
            data = build_cache(config)
            print(f"缓存就绪：{project_path(config['data']['cache'])} 形状={data.frames.shape}",
                  flush=True)
            return
        preceding = None
        if args.resume:
            preceding = validate_checkpoint_keys(
                load_checkpoint(args.resume.expanduser()), "续训")["config"]
        config = resolve_config(args, base=preceding)
        if args.resume is not None:
            explicit = args.run_dir is not None or any(
                override.partition("=")[0].strip() == "train.run_dir" for override in args.overrides)
            if not explicit:
                # Resume target is fixed by the checkpoint; a YAML default must not redirect it.
                config["train"]["run_dir"] = fill_missing(preceding)["train"]["run_dir"]
        if args.limit_batches is not None:
            config["train"]["limit_batches"] = args.limit_batches
        if args.run_dir is not None:
            config["train"]["run_dir"] = str(args.run_dir)
        run_dir = train(config, resume=args.resume, save_synthetic=args.save_synthetic)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"训练失败：{exc}\n")
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"训练完成：{run_dir}", flush=True)


if __name__ == "__main__":
    main()
