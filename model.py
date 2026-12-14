"""Two-scale shifted-window encoder and convolutional recurrent predictor."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelLayerNorm(nn.LayerNorm):
    """LayerNorm applied over the channel axis of a (B, C, H, W) tensor."""

    def forward(self, x) -> torch.Tensor:
        """Normalize (B, C, H, W) features across the channel axis."""
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ConvLSTMCell(nn.Module):
    """Single ConvLSTM cell: four gates from one convolution over [x, h]."""

    def __init__(self, in_channels, hidden_channels, spatial, norm="channel", kernel_size=3):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("ConvLSTM kernel_size 必须为正奇数")
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels,
                              kernel_size, padding=kernel_size // 2)
        if norm == "channel":
            make_norm = lambda: ChannelLayerNorm(hidden_channels)
        elif norm == "full":
            make_norm = lambda: nn.LayerNorm((hidden_channels, *spatial))
        elif norm == "none":
            make_norm = nn.Identity
        else:
            raise ValueError("model.norm 应为 none、channel 或 full")
        self.norms = nn.ModuleList(make_norm() for _ in range(4))

    def forward(self, x, h_prev, c_prev) -> tuple:
        """Update (h, c) from the current frame and the previous state.

        Args:
            x: current frame features (B, in_channels, H, W).
            h_prev: previous hidden state (B, hidden_channels, H, W).
            c_prev: previous cell state (B, hidden_channels, H, W).

        Returns:
            Updated ``(h_next, c_next)`` of the same spatial shape.
        """
        gates = self.conv(torch.cat((x, h_prev), dim=1)).split(self.hidden_channels, dim=1)
        i, f, o, g = (norm(gate) for norm, gate in zip(self.norms, gates))
        c_next = f.sigmoid() * c_prev + i.sigmoid() * g.tanh()
        h_next = o.sigmoid() * c_next.tanh()
        return h_next, c_next


class ConvLSTM(nn.Module):
    """Stack of ConvLSTM layers; h flows upward, (h, c) flows across time."""

    def __init__(self, in_channels, hidden_channels, out_channels, spatial, norm):
        super().__init__()
        if not hidden_channels or min(hidden_channels) < 1:
            raise ValueError("model.hidden_channels 必须是非空的正通道数列表")
        self.hidden_channels = tuple(hidden_channels)
        self.fixed_spatial = tuple(spatial) if norm == "full" else None
        self.layers = nn.ModuleList(
            ConvLSTMCell(in_channels if layer == 0 else hidden_channels[layer - 1],
                         channels, spatial, norm)
            for layer, channels in enumerate(hidden_channels)
        )
        self.conv1x1 = nn.Conv2d(hidden_channels[-1], out_channels, kernel_size=1)

    def begin_state(self, batch_size, height, width, device, dtype=None) -> list:
        """Return zero-initialized (h, c) pairs for every layer.

        Args:
            batch_size: batch dimension.
            height: feature-grid height.
            width: feature-grid width.
            device: target device.
            dtype: optional tensor dtype.
        """
        return [(torch.zeros((batch_size, ch, height, width), device=device, dtype=dtype),
                 torch.zeros((batch_size, ch, height, width), device=device, dtype=dtype))
                for ch in self.hidden_channels]

    def step(self, x, hidden=None) -> tuple:
        """Advance all layers by one frame, returning (output, new_state).

        Args:
            x: one frame of features (B, C, H, W).
            hidden: optional list of (h, c) pairs, one per layer.
        """
        b, _, h, w = x.shape
        if self.fixed_spatial is not None and (h, w) != self.fixed_spatial:
            raise ValueError(f"full LayerNorm 要求特征尺寸 {self.fixed_spatial}，收到 {(h, w)}")
        if hidden is None:
            hidden = self.begin_state(b, h, w, x.device, x.dtype)
        if len(hidden) != len(self.layers):
            raise ValueError(f"ConvLSTM 需要 {len(self.layers)} 组 (h, c) 状态，收到 {len(hidden)} 组")
        new_hidden = []
        for index, (cell, (h_prev, c_prev)) in enumerate(zip(self.layers, hidden)):
            expected = (b, self.hidden_channels[index], h, w)
            if h_prev.shape != expected or c_prev.shape != expected:
                raise ValueError(f"第 {index + 1} 层的 h、c 都应为 {expected}，"
                                 f"收到 {tuple(h_prev.shape)} 和 {tuple(c_prev.shape)}")
            # Only h is passed up; both h and c are stored for this layer's next time step.
            x, c = cell(x, h_prev, c_prev)
            new_hidden.append((x, c))
        return self.conv1x1(x), new_hidden

    def forward(self, x, hidden=None) -> tuple:
        """Process a (B, T, C, H, W) sequence and return outputs plus final state.

        Args:
            x: sequence of feature frames.
            hidden: optional initial (h, c) state per layer.
        """
        if x.ndim != 5 or x.shape[1] == 0:
            raise ValueError("ConvLSTM 需要非空的 (B, T, C, H, W) 序列")
        outputs = []
        for frame in x.unbind(dim=1):
            output, hidden = self.step(frame, hidden)
            outputs.append(output)
        return torch.stack(outputs, dim=1), hidden


def _partition(x, window):
    b, h, w, c = x.shape
    return (x.reshape(b, h // window, window, w // window, window, c)
            .permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, c))


def _join(windows, b, h, w, window):
    return (windows.reshape(b, h // window, w // window, window, window, -1)
            .permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, -1))


class WindowAttention(nn.Module):
    """Multi-head attention within one square window with relative bias."""

    def __init__(self, channels, window, heads):
        super().__init__()
        if heads < 1 or channels % heads:
            raise ValueError(f"特征通道数 {channels} 必须能被正的注意力头数 {heads} 整除")
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        self.relative_bias = nn.Parameter(torch.empty((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.relative_bias, std=0.02)
        axis = torch.arange(window)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij")).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :] + window - 1
        self.register_buffer("relative_index", rel[0] * (2 * window - 1) + rel[1], persistent=False)

    def forward(self, x, mask) -> torch.Tensor:
        """Apply attention to (num_windows, tokens, channels) windows.

        Args:
            x: partitioned window tokens.
            mask: optional shifted/padding attention mask or None.
        """
        n, tokens, channels = x.shape
        q, k, v = (self.qkv(x).reshape(n, tokens, 3, self.heads, self.head_dim)
                   .permute(2, 0, 3, 1, 4).unbind(dim=0))
        logits = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_bias[self.relative_index].permute(2, 0, 1)
        logits = logits + bias.to(dtype=logits.dtype)
        if mask is not None:
            logits = logits.reshape(-1, mask.shape[0], self.heads, tokens, tokens)
            logits = logits.masked_fill(mask[None, :, None], float("-inf")).reshape(
                n, self.heads, tokens, tokens)
        out = logits.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(n, tokens, channels))


class SwinBlock(nn.Module):
    """Window or shifted-window attention block with residual MLP."""

    def __init__(self, channels, window, heads, *, shifted):
        super().__init__()
        self.window = window
        self.shift = window // 2 if shifted else 0
        self.attention = WindowAttention(channels, window, heads)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, 4 * channels), nn.GELU(),
                                 nn.Linear(4 * channels, channels))
        # Derived, size-dependent state: keep it out of ``state_dict`` and DDP broadcasts.
        self._mask = None
        self._mask_key = None

    def _attention_mask(self, h, w, hp, wp, sh, sw, device):
        """Compute the shifted-window/padding mask for the current input size."""
        if (h, w) == (hp, wp) and (sh, sw) == (0, 0):
            return None
        key = (h, w, sh, sw, device)
        if key == self._mask_key:
            return self._mask
        row = torch.arange(hp, device=device)[:, None]
        col = torch.arange(wp, device=device)[None, :]
        window = self.window
        if sh or sw:
            rh = ((row >= hp - window).long() + (row >= hp - sh).long()) if sh else torch.zeros_like(row)
            rw = ((col >= wp - window).long() + (col >= wp - sw).long()) if sw else torch.zeros_like(col)
            region = _partition((3 * rh + rw)[None, :, :, None], window).squeeze(-1)
            mask = region[:, :, None] != region[:, None, :]
        else:
            mask = None
        if (h, w) != (hp, wp):
            valid = (row < h) & (col < w)
            valid = torch.roll(valid, shifts=(-sh, -sw), dims=(0, 1))
            valid = _partition(valid[None, :, :, None], window).squeeze(-1)
            # Padding is never seen by real queries. Keep a key for discarded padded queries.
            pad_mask = valid[:, :, None] & ~valid[:, None, :]
            mask = pad_mask if mask is None else mask | pad_mask
        self._mask, self._mask_key = mask, key
        return mask

    def forward(self, x) -> torch.Tensor:
        """Apply attention and MLP to a (B, H, W, C) feature map."""
        b, h, w, _ = x.shape
        m = self.window
        ph, pw = -h % m, -w % m
        sh, sw = (self.shift if h > m else 0), (self.shift if w > m else 0)
        z = F.pad(self.norm1(x), (0, 0, 0, pw, 0, ph))
        if sh or sw:
            z = torch.roll(z, shifts=(-sh, -sw), dims=(1, 2))
        windows = _partition(z, m)
        mask = self._attention_mask(h, w, h + ph, w + pw, sh, sw, x.device)
        z = _join(self.attention(windows, mask), b, h + ph, w + pw, m)
        if sh or sw:
            z = torch.roll(z, shifts=(sh, sw), dims=(1, 2))
        x = x + z[:, :h, :w]
        return x + self.mlp(self.norm2(x))


class SwinEncoder(nn.Module):
    """Two-scale Swin encoder: fine blocks, a downsampled coarse stage, fused."""

    def __init__(self, channels, features, patch, window, heads):
        super().__init__()
        self.patch = nn.Sequential(nn.Conv2d(channels, features, patch, stride=patch),
                                   ChannelLayerNorm(features))
        self.fine = nn.Sequential(*(SwinBlock(features, window, heads[0], shifted=shifted)
                                    for shifted in (False, True)))
        self.down = nn.Sequential(nn.Conv2d(features, 2 * features, 3, stride=2, padding=1),
                                  ChannelLayerNorm(2 * features))
        self.coarse = nn.Sequential(*(SwinBlock(2 * features, window, heads[1], shifted=shifted)
                                      for shifted in (False, True)))
        self.fuse = nn.Conv2d(3 * features, features, kernel_size=1)

    def forward(self, x) -> torch.Tensor:
        """Encode a (B, C, H, W) field into (B, features, H/p, W/p) features."""
        fine = self.fine(self.patch(x).movedim(1, -1)).movedim(-1, 1)
        coarse = self.coarse(self.down(fine).movedim(1, -1)).movedim(-1, 1)
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((fine, coarse), dim=1))


class SwinConvLSTM(nn.Module):
    """Swin spatial encoder + ConvLSTM temporal evolution + field decoder."""

    def __init__(self, spatial, config, channels=5):
        super().__init__()
        features, patch, window = (config[k] for k in ("features", "patch_size", "window_size"))
        if min(features, patch, window, *spatial) < 1:
            raise ValueError("特征通道数、patch、窗口及空间尺寸必须为正")
        self.patch_size = patch
        self.channels = channels
        self.fixed_spatial = tuple(spatial) if config["norm"] == "full" else None
        if config["use_swin"]:
            if len(config["heads"]) != 2:
                raise ValueError("model.heads 必须给出细尺度和粗尺度的头数")
            self.encoder = SwinEncoder(channels, features, patch, window, config["heads"])
        else:
            self.encoder = nn.Conv2d(channels, features, 3, stride=patch, padding=1)
        feature_shape = tuple((size + patch - 1) // patch for size in spatial)
        self.recurrent = ConvLSTM(features, config["hidden_channels"], features,
                                   feature_shape, config["norm"])
        mid = max(1, features // 2)
        self.decoder_low = nn.Sequential(nn.Conv2d(features, mid, 3, padding=1), nn.GELU())
        self.decoder_high = nn.Sequential(nn.Conv2d(mid, 64, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(64, channels, 1))

    def encode(self, x) -> torch.Tensor:
        """Encode one field (B, C, H, W) into feature-grid space."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"编码器需要 (B, {self.channels}, H, W) 输入")
        h, w = x.shape[-2:]
        if self.fixed_spatial is not None and (h, w) != self.fixed_spatial:
            raise ValueError(f"full LayerNorm 要求输入尺寸 {self.fixed_spatial}，收到 {(h, w)}")
        p = self.patch_size
        return self.encoder(F.pad(x, (0, -w % p, 0, -h % p)))

    def decode(self, feat, spatial) -> torch.Tensor:
        """Decode feature maps back to a (B, C, H, W) field.

        Args:
            feat: feature grid (B, features, Hf, Wf).
            spatial: target (H, W) field size.
        """
        h, w = spatial
        p = self.patch_size
        feat = F.interpolate(self.decoder_low(feat), size=(h + (-h % p), w + (-w % p)),
                             mode="bilinear", align_corners=False)
        return self.decoder_high(feat)[..., :h, :w]

    def step(self, x, hidden=None) -> tuple:
        """Encode, advance the recurrent state, and decode one frame.

        Args:
            x: one field frame (B, C, H, W).
            hidden: optional recurrent state per layer.
        """
        feat, hidden = self.recurrent.step(self.encode(x), hidden)
        return self.decode(feat, x.shape[-2:]), hidden

    def forward(self, x, hidden=None, roll_steps=0) -> tuple:
        """Predict next frames for a (B, T, C, H, W) history window.

        Args:
            x: input history window.
            hidden: optional initial (h, c) state per layer.
            roll_steps: when > 0, also return ``roll_steps`` autoregressive
                forecasts computed inside this forward (DDP-safe).

        Returns:
            (pred, hidden) or (pred, forecasts) when ``roll_steps`` is set.
        """
        if x.ndim != 5 or x.shape[1] == 0:
            raise ValueError("模型需要非空的 (B, T, C, H, W) 序列")
        b, t, _, h, w = x.shape
        feats = self.encode(x.flatten(0, 1)).unflatten(0, (b, t))
        pred, hidden = self.recurrent(feats, hidden)
        pred = self.decode(pred.flatten(0, 1), (h, w)).unflatten(0, (b, t))
        if roll_steps:
            # Computed inside this forward so a DDP wrapper sees the whole training graph.
            return pred, self.rollout_from(pred[:, -1], hidden, roll_steps)
        return pred, hidden

    def rollout_from(self, first_pred, hidden, steps) -> torch.Tensor:
        """Continue from the already available first forecast and history state.

        Args:
            first_pred: forecast of the first step (B, C, H, W).
            hidden: recurrent state after the history window.
            steps: total forecast steps, including ``first_pred``.

        Returns:
            Forecasts stacked as (B, steps, C, H, W).
        """
        if steps < 1:
            raise ValueError("推演步数必须为正")
        forecasts = [first_pred]
        for _ in range(1, steps):
            frame, hidden = self.step(forecasts[-1], hidden)
            forecasts.append(frame)
        return torch.stack(forecasts, dim=1)

    def rollout(self, history, steps) -> torch.Tensor:
        """Return (B, steps, C, H, W); the caller controls gradient tracking.

        Args:
            history: (B, T, C, H, W) input window used to warm up the state.
            steps: total forecast steps.

        Returns:
            Autoregressive forecasts stacked along the time axis.
        """
        sequence, hidden = self(history)
        return self.rollout_from(sequence[:, -1], hidden, steps)
