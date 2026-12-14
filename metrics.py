"""Errors and probe statistics for aligned offline forecasts."""

import numpy as np


def _index(index, size, label):
    if type(index) is not int or not -size <= index < size:
        raise ValueError(f"{label}={index!r} 越界，允许范围 [{-size}, {size - 1}]")
    return index % size


def estimate_period(signal) -> tuple:
    """Estimate a dominant pressure-probe period in sampled frames, or abstain."""
    signal = np.asarray(signal, dtype=np.float64)
    n = len(signal)
    freq = np.fft.rfftfreq(n)
    power = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(n))) ** 2
    if n < 16:
        return None, "时窗不足 16 个采样帧", freq, power
    if np.ptp(signal) <= 1e-6 * float(np.abs(signal).max()):
        return None, "压力信号近乎恒定", freq, power
    peak = int(power[1:].argmax()) + 1
    if peak < 2 or not 0.02 <= freq[peak] <= 0.5:
        return None, "主周期不在搜索频段内，或时窗不足两个周期", freq, power
    positive_power = power[1:]
    if (power[peak] < 0.35 * positive_power.sum()
            or power[peak] < 6 * np.median(positive_power)):
        return None, "频谱没有足够突出的主峰", freq, power
    return float(1 / freq[peak]), None, freq, power


def rollout_metrics(pred, truth, norm, variables, *, probe, exit_y_index, sample_dt_seconds) -> tuple:
    """Compute per-step MSE, section means and a pressure-probe period estimate.

    Args:
        pred: normalized forecasts (steps, channels, H, W).
        truth: normalized ground truth of the same shape.
        norm: per-channel normalization statistics.
        variables: channel names in order.
        probe: optional (y, x) probe location.
        exit_y_index: row used for section means.
        sample_dt_seconds: optional sampling interval in seconds.
    """
    if pred.ndim != 4 or pred.shape != truth.shape or len(pred) == 0 or pred.shape[1] != len(variables):
        raise ValueError("预测与真值应是形状相同的非空 (steps, channels, H, W) 数组")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("预测或真值含有 NaN/Inf，停止评估")
    _, _, h, w = pred.shape
    if probe is None:
        probe = (h // 2, w // 2)
    if len(probe) != 2:
        raise ValueError("eval.probe 必须为 [y, x]")
    y, x = (_index(i, size, "eval.probe") for i, size in zip(probe, (h, w)))
    exit_y = _index(exit_y_index, h, "eval.exit_y_index")
    error = np.subtract(pred, truth, dtype=np.float64)
    np.square(error, out=error)
    per_channel = error.mean(axis=(-1, -2))
    del error
    raw_mse = per_channel * norm.std.astype(np.float64) ** 2
    pred_raw, truth_raw = norm.denormalize(pred), norm.denormalize(truth)
    if not np.isfinite(pred_raw).all() or not np.isfinite(truth_raw).all():
        raise ValueError("反归一化后存在 NaN/Inf，请核对数据尺度")

    stats = {}
    for var in ("p", "T"):
        if var not in variables:
            stats[var] = None
            continue
        c = variables.index(var)
        a = pred_raw[:, c, exit_y].mean(axis=-1, dtype=np.float64)
        b = truth_raw[:, c, exit_y].mean(axis=-1, dtype=np.float64)
        stats[var] = {"pred": a.tolist(), "truth": b.tolist(), "mae": float(np.abs(a - b).mean())}

    period = {"probe_yx": [y, x], "pred_frames": None, "truth_frames": None,
              "pred_seconds": None, "truth_seconds": None, "relative_error": None}
    spectra = None
    if "p" in variables:
        c = variables.index("p")
        periods = {}
        spectra = {}
        for label, raw in (("pred", pred_raw), ("truth", truth_raw)):
            value, reason, frequency, power = estimate_period(raw[:, c, y, x])
            periods[label] = value
            period[f"{label}_frames"] = value
            period[f"{label}_reason"] = reason
            if value is not None and sample_dt_seconds is not None:
                period[f"{label}_seconds"] = value * sample_dt_seconds
            spectra[label] = power
        spectra["frequency"] = frequency
        if periods["pred"] is not None and periods["truth"] is not None:
            period["relative_error"] = abs(periods["pred"] / periods["truth"] - 1)
    else:
        period["pred_reason"] = period["truth_reason"] = "通道表不包含压力 p"

    return {
        "steps": list(range(1, len(pred) + 1)),
        "mse_normalized": per_channel.mean(axis=1).tolist(),
        "mse_original_by_variable": {var: raw_mse[:, c].tolist() for c, var in enumerate(variables)},
        "exit": {"y_index": exit_y, "variables": stats},
        "pressure_probe_period": period,
    }, pred_raw, truth_raw, spectra


def write_analysis(path, metrics) -> None:
    """Write an evidence-bounded degradation analysis in Markdown.

    Args:
        path: output Markdown file.
        metrics: metrics dictionary from :func:`rollout_metrics`.
    """
    mse = metrics["mse_normalized"]
    n = len(mse)
    first, last = mse[0], mse[-1]
    worst_step = int(np.argmax(mse)) + 1
    period = metrics["pressure_probe_period"]
    window = metrics["window"]
    lines = ["# 滚动推演评估", ""]
    if metrics["synthetic"]:
        lines += ["**数据为无量纲合成序列，仅用于验证程序；不代表真实流场预测结果。**", ""]
    elif not metrics["metadata_verified"]:
        lines += ["**通道名称和截面位置尚未核实，压力、温度及周期相关结果只能按配置假设解读。**", ""]
    lines += [
        f"- 测试窗口：从采样帧 {window['history_start']} 起输入 {window['history_frames']} 帧，"
        f"预测采样帧 {window['first_target']}–{window['last_target']}。",
        f"- 模型：{'Swin + ConvLSTM' if metrics['use_swin'] else '卷积编码器 + ConvLSTM'}；"
        f"checkpoint 第 {metrics['checkpoint_epoch']} 轮。",
        "", "## 短期与长时误差", "",
        f"- 首步归一化全场 MSE：{first:.6g}。",
    ]
    if n > 1:
        lines.append(f"- 第 {n} 步 MSE：{last:.6g}；本窗口最大误差出现在第 {worst_step} 步（{max(mse):.6g}）。")
        if first > 0:
            lines.append(f"- 末步误差是首步的 {last / first:.3g} 倍；这不表示误差逐步单调变化。")
        else:
            lines.append("- 首步误差为零，不计算末步与首步之比。")
    else:
        lines.append("- 只有一步，不能判断随推演步数变化的规律。")
    lines += ["", "## 探针周期与截面统计", ""]
    for key, label in (("truth", "真值"), ("pred", "预测")):
        value = period[f"{key}_frames"]
        seconds = period[f"{key}_seconds"]
        if value is None:
            lines.append(f"- {label}主周期未判定：{period[f'{key}_reason']}。")
        else:
            extra = "" if seconds is None else f"（{seconds:.6g} s）"
            lines.append(f"- {label}探针主周期：{value:.4g} 个采样帧{extra}。")
    if period["relative_error"] is not None:
        lines.append(f"- 主周期相对误差：{period['relative_error']:.2%}。")
    lines.append(f"- 截面取降采样后第 {metrics['exit']['y_index']} 行，沿宽度求平均。")
    for variable, values in metrics["exit"]["variables"].items():
        if values is not None:
            lines.append(f"- 截面均值 {variable} 的 MAE：{values['mae']:.6g}（原数据尺度）。")
    lines += ["", "## 如何解释", "",
              "测试时每步把预测而非真值作为下一步输入。前一步的偏差可能改变后续输入，"
              "导致相位或局部结构误差累积；是否发生需要结合逐步误差及真值/预测云图判断。",
              "当前只评估一个起点，不能据此断言长期稳定性。未在相同测试窗口和预处理下评估"
              "单步 U-Net 基线，因此不作模型优劣结论。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
