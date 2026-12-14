"""Normalized prediction losses and an opt-in continuity residual."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def continuity_loss(fields, indices, dx, dy, dt, density_scale) -> torch.Tensor:
    """Approximate continuity residual on denormalized consecutive fields.

    Args:
        fields: denormalized (B, T, C, H, W) sequence.
        indices: (rho, u, v) channel indices.
        dx: spatial grid spacing along width (m).
        dy: spatial grid spacing along height (m).
        dt: temporal sampling interval (s).
        density_scale: reference density for residual normalization.
    """
    rho, u, v = (fields[:, :, index] for index in indices)
    if min(rho.shape[-2:]) < 3:
        raise ValueError("连续性残差要求空间高、宽均至少为 3")
    mass_x, mass_y = rho[:, 1:] * u[:, 1:], rho[:, 1:] * v[:, 1:]
    drho = (rho[:, 1:, 1:-1, 1:-1] - rho[:, :-1, 1:-1, 1:-1]) / dt
    div_x = (mass_x[..., 1:-1, 2:] - mass_x[..., 1:-1, :-2]) / (2 * dx)
    div_y = (mass_y[..., 2:, 1:-1] - mass_y[..., :-2, 1:-1]) / (2 * dy)
    return ((drho + div_x + div_y) * dt / density_scale).square().mean()


class ForecastLoss(nn.Module):
    """Next-frame MSE with optional multi-step rollback and continuity residual."""

    def __init__(self, config, data_config, norm, *, synthetic):
        super().__init__()
        self.roll_weight, self.physics_weight = (config[k] for k in ("roll_weight", "physics_weight"))
        if any(not math.isfinite(w) or w < 0 for w in (self.roll_weight, self.physics_weight)):
            raise ValueError("损失权重必须为有限的非负数")
        self.roll_steps = config["roll_steps"]
        if self.roll_weight and not 1 <= self.roll_steps <= data_config["pred_len"]:
            raise ValueError("loss.roll_steps 应在 1 与 data.pred_len 之间")
        if self.physics_weight:
            variables = data_config["variables"]
            dt = data_config["dt_seconds"]
            dx, dy = config["dx"], config["dy"]
            if (synthetic or not data_config["metadata_verified"]
                    or not set(("rho", "u", "v")).issubset(variables)
                    or any(v is None or not math.isfinite(v) or v <= 0 for v in (dx, dy, dt))):
                raise ValueError("连续性残差仅用于已核实变量、SI 单位和采样间隔的真实数据；"
                                 "需要 rho/u/v、loss.dx/dy（降采样后的米制网格间距）、"
                                 "data.dt_seconds（原始帧间隔）以及 data.metadata_verified=true")
            self.indices = tuple(variables.index(name) for name in ("rho", "u", "v"))
            self.spacing = (dx, dy, dt * data_config["frame_stride"])
            self.register_buffer("mean", torch.as_tensor(norm.mean).view(1, 1, -1, 1, 1))
            self.register_buffer("std", torch.as_tensor(norm.std).view(1, 1, -1, 1, 1))

    def forward(self, model, x, y_next, y_future) -> torch.Tensor:
        """Compute the total objective for one training/evaluation batch.

        Args:
            model: model to evaluate (optionally DDP-wrapped).
            x: input history window (B, T, C, H, W).
            y_next: teacher-forced next-frame targets.
            y_future: future-frame targets for the rollout term.
        """
        if self.roll_weight:
            pred, forecasts = model(x, roll_steps=self.roll_steps)
        else:
            pred, _ = model(x)
        total = F.mse_loss(pred.float(), y_next.float())
        if self.roll_weight:
            total = total + self.roll_weight * F.mse_loss(forecasts.float(),
                                                         y_future[:, :self.roll_steps].float())
        if self.physics_weight:
            # The first observed frame anchors the sequence of next-frame predictions.
            frames = torch.cat((x[:, :1].float(), pred.float()), dim=1) * self.std + self.mean
            total = total + self.physics_weight * continuity_loss(
                frames, self.indices, *self.spacing, self.std[0, 0, self.indices[0], 0, 0])
        return total
