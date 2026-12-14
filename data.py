"""HDF5 ingestion, train-only normalization and time-ordered sequence windows."""

from dataclasses import dataclass
from itertools import permutations
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from common import atomic_write, grid_to_extent, project_path, write_json

RAW_SPATIAL_SHAPE = (256, 1408)
COORDINATE_KEYS = ("RDE_data_coordinate", "coordinates")
CHANNELS = 5
CACHE_VERSION = 1


def _layouts(shape, axes, layout, spatial):
    if layout == "auto":
        choices = ("".join(p) for p in permutations(axes))
    elif len(layout) == len(axes) and set(layout) == set(axes):
        choices = (layout,)
    else:
        return []
    return [order for order in choices
            if (shape[order.index("H")], shape[order.index("W")]) == spatial
            and ("C" not in axes or shape[order.index("C")] == CHANNELS)
            and shape[order.index("T")] > 0]


def find_field_dataset(h5, config, spatial) -> tuple:
    """Locate the five-channel field dataset(s) and a unique layout order.

    Args:
        h5: open HDF5 file handle.
        config: data configuration (dataset_key, layout, variables).
        spatial: expected (H, W) spatial size of the fields.

    Returns:
        ``(datasets, layout)`` with the fields and a unique axis order.
    """
    datasets = {}

    def collect(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    h5.visititems(collect)
    fields = {name: ds for name, ds in datasets.items()
              if "coord" not in name.rsplit("/", 1)[-1].lower()
              and ds.ndim in (3, 4) and ds.dtype.kind in "iuf"}
    key, names = config["dataset_key"], config["variable_keys"]
    layout = config["layout"].upper() if config["layout"].lower() != "auto" else "auto"
    if key and names:
        raise ValueError("data.dataset_key 和 data.variable_keys 只能设置一个")

    if key:
        key = key.strip("/")
        if key not in fields or fields[key].ndim != 4:
            raise ValueError(f"{key!r} 不是四维五通道流场 dataset；坐标不能用于训练")
        options = _layouts(fields[key].shape, "TCHW", layout, spatial)
        if len(options) != 1:
            raise ValueError(f"{key} 的形状 {fields[key].shape} 无法唯一匹配空间尺寸 {spatial}，"
                             "请检查 data.layout、data.spatial")
        return (fields[key],), options[0]

    if names is None:
        candidates = [(ds, _layouts(ds.shape, "TCHW", layout, spatial))
                      for ds in fields.values() if ds.ndim == 4]
        candidates = [(ds, orders) for ds, orders in candidates if orders]
        if candidates:
            candidates.sort(key=lambda pair: pair[0].nbytes, reverse=True)
            ds, orders = candidates[0]
            if len(candidates) > 1 and ds.nbytes == candidates[1][0].nbytes:
                raise ValueError("找到多个同样大的五通道 dataset，请设置 data.dataset_key")
            if len(orders) != 1:
                raise ValueError(f"{ds.name} {ds.shape} 的维度有歧义，请设置 data.layout")
            return (ds,), orders[0]
        groups = [[name for name, ds in fields.items() if ds.ndim == 3
                   and name.rsplit("/", 1)[-1].casefold() == variable.casefold()]
                  for variable in config["variables"]]
        if all(len(group) == 1 for group in groups):
            names = [group[0] for group in groups]

    if names is not None:
        names = [name.strip("/") for name in names]
        if (len(set(names)) != CHANNELS or len(names) != CHANNELS
                or any(name not in fields or fields[name].ndim != 3 for name in names)):
            raise ValueError("data.variable_keys 必须按变量顺序列出 5 个不同的三维流场键")
        chosen = tuple(fields[name] for name in names)
        orders = _layouts(chosen[0].shape, "THW", layout, spatial)
        if len(orders) != 1 or any(ds.shape != chosen[0].shape for ds in chosen):
            raise ValueError("三维变量键必须有一致的形状和唯一布局，请检查 data.layout、data.spatial")
        return chosen, orders[0]

    available = ", ".join(f"{name}: {ds.shape}" for name, ds in list(datasets.items())[:8])
    raise ValueError("未找到五通道时序流场。需要 RDE_data_H2.h5，坐标 HDF5 不能代替流场；"
                     "多个变量键请按顺序设置 data.variable_keys。"
                     f"预期空间尺寸 {spatial}；文件内 dataset: {available or '无'}")


def _coordinates(h5):
    for key in COORDINATE_KEYS:
        if key in h5:
            grid = h5[key][...]
            if grid.ndim != 3 or grid.shape[0] != 2 or not np.isfinite(grid).all():
                raise ValueError(f"坐标 {key} 应为有限的 (2, H, W) 数组，收到 {grid.shape}")
            return grid.astype(np.float32, copy=False)
    raise ValueError(f"{h5.filename} 无坐标键 {', '.join(COORDINATE_KEYS)}")


def _pool(block, factors):
    sh, sw = factors
    if (sh, sw) == (1, 1):
        return block
    h, w = block.shape[-2:]
    return block.reshape(*block.shape[:-2], h // sh, sh, w // sw, sw).mean(axis=(-3, -1))


def _read_field_file(config, path):
    """Pool the five-channel HDF5 fields and load the optional coordinate grid."""
    try:
        with h5py.File(path, "r") as h5:
            return _read_field_file_with(h5, config, path)
    except OSError as exc:
        raise FileNotFoundError(f"缺少时序流场文件 {path}。请放入 RDE_data_H2.h5 或用 --h5 指定；"
                                "仅验证流程可用 --synthetic。") from exc


def _read_field_file_with(h5, config, path):
    synthetic = bool(h5.attrs.get("synthetic_fixture", False))
    grid = None
    if synthetic and "coordinates" in h5:
        grid = _coordinates(h5)
    elif config["coord"] is not None:
        coord_path = project_path(config["coord"])
        if coord_path.is_file():
            with h5py.File(coord_path, "r") as coords:
                grid = _coordinates(coords)
        else:
            print(f"未找到坐标文件 {coord_path}，使用像素轴。", flush=True)
    spatial = tuple(config["spatial"] or (grid.shape[-2:] if grid is not None else RAW_SPATIAL_SHAPE))
    if grid is not None and grid.shape[-2:] != spatial:
        raise ValueError(f"坐标尺寸 {grid.shape[-2:]} 与配置原始空间尺寸 {spatial} 不符")
    datasets, layout = find_field_dataset(h5, config, spatial)
    factors = (1, 1) if synthetic else tuple(config["downsample"])
    h, w = spatial
    sh, sw = factors
    if h % sh or w % sw:
        raise ValueError(f"空间尺寸 {spatial} 不能被降采样因子 {factors} 整除")
    stride, chunk = config["frame_stride"], config["chunk_frames"]
    axis = layout.index("T")
    total = datasets[0].shape[axis]
    count = (total + stride - 1) // stride
    print(f"HDF5 {path}: " + ", ".join(f"{ds.name} {ds.shape}" for ds in datasets)
          + f"；布局 {layout} → TCHW，采样后 {(count, CHANNELS, h // sh, w // sw)}", flush=True)
    frames = np.empty((count, CHANNELS, h // sh, w // sw), dtype=np.float32)
    selection = [slice(None)] * len(layout)
    if len(datasets) == 1:
        axes = tuple(layout.index(axis_name) for axis_name in "TCHW")
    else:
        axes = tuple(layout.index(axis_name) for axis_name in "THW")
    for offset in range(0, count, chunk):
        end = min(offset + chunk, count)
        selection[axis] = slice(offset * stride, end * stride, stride)
        blocks = [np.asarray(ds[tuple(selection)], dtype=np.float32).transpose(axes)
                  for ds in datasets]
        block = blocks[0] if len(blocks) == 1 else np.stack(blocks, axis=1)
        pooled = _pool(block, factors)
        if not np.isfinite(pooled).all():
            raise ValueError(f"流场在采样帧 {offset} 至 {end - 1} 中含 NaN/Inf")
        frames[offset:end] = pooled
    return frames, None if grid is None else _pool(grid, factors), synthetic


def synthetic_fields(count: int, spatial, seed: int) -> tuple:
    """Generate dimensionless moving patterns for I/O and optimizer smoke tests.

    Args:
        count: number of frames to generate.
        spatial: (height, width) of each two-dimensional field.
        seed: random seed for per-channel phases.

    Returns:
        A ``(count, CHANNELS, H, W)`` float32 array and a ``(2, H, W)`` grid.
    """
    h, w = spatial
    y, x = np.meshgrid(np.linspace(0, 1, h, endpoint=False, dtype=np.float32),
                       np.linspace(0, 1, w, endpoint=False, dtype=np.float32), indexing="ij")
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, CHANNELS)
    sequence = np.empty((count, CHANNELS, h, w), dtype=np.float32)
    for t in range(count):
        for c in range(CHANNELS):
            theta = 2 * np.pi * (x - t / 18) + phase[c]
            sequence[t, c] = ((1 + 0.2 * c) * np.cos(theta) * (0.7 + 0.3 * y)
                              + 0.25 * np.sin(2 * theta + 2 * np.pi * y))
    return sequence, np.stack((x, y))


def save_synthetic_fields(path, frames, coords) -> None:
    """Write a synthetic fixture HDF5 file with fields and coordinates.

    Args:
        path: output HDF5 path (must not exist).
        frames: (T, C, H, W) float32 array.
        coords: (2, H, W) coordinate grid.
    """
    with h5py.File(path, "x") as h5:
        h5.attrs["synthetic_fixture"] = True
        h5.create_dataset("fields", data=frames, chunks=(1, *frames.shape[1:]))
        h5.create_dataset("coordinates", data=coords)


def temporal_splits(total: int, fractions) -> dict:
    """Return time-ordered train/val/test boundaries for ``total`` frames.

    Args:
        total: number of sampled frames.
        fractions: three positive proportions summing to 1.

    Returns:
        ``{"train": (lo, hi), "val": (lo, hi), "test": (lo, hi)}``.
    """
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or not math.isclose(sum(fractions), 1.0):
        raise ValueError("data.split 应为总和等于 1 的三个正比例（训练、验证、测试）")
    train_end = math.floor(total * fractions[0])
    val_end = train_end + math.floor(total * fractions[1])
    if not 0 < train_end < val_end < total:
        raise ValueError(f"{total} 个采样帧不足以划分非空的训练、验证与测试集")
    return {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, total)}


@dataclass
class Normalization:
    """Per-channel z-score statistics fitted on the training split only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train, chunk: int) -> "Normalization":
        """Fit per-channel mean/std on ``train`` frames in bounded-memory chunks.

        Args:
            train: (T, C, H, W) training-split frames.
            chunk: number of frames processed per accumulation step.
        """
        axes = (0, 2, 3)
        count = train.shape[0] * train.shape[2] * train.shape[3]
        mean = train.sum(axis=axes, dtype=np.float64) / count
        squared = np.zeros(train.shape[1], dtype=np.float64)
        for start in range(0, len(train), chunk):
            residual = train[start:start + chunk].astype(np.float64) - mean[:, None, None]
            np.square(residual, out=residual)
            squared += residual.sum(axis=axes)
        std = np.sqrt(squared / count)
        return cls(mean.astype(np.float32), np.where(std > 1e-8, std, 1).astype(np.float32))

    @classmethod
    def from_dict(cls, state: dict) -> "Normalization":
        """Rebuild statistics from a checkpoint or cache metadata dictionary."""
        mean, std = (np.asarray(state[k], dtype=np.float32) for k in ("mean", "std"))
        if (mean.shape != (CHANNELS,) or std.shape != (CHANNELS,)
                or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
            raise ValueError("checkpoint 中的归一化统计不合法")
        return cls(mean, std)

    def as_dict(self) -> dict:
        """Return the statistics as JSON-serializable lists."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    def normalize(self, frames) -> None:
        """In-place z-score normalization of a (..., C, H, W) array."""
        frames -= self.mean[:, None, None]
        frames /= self.std[:, None, None]

    def denormalize(self, frames) -> np.ndarray:
        """Reverse the z-score transform (returns a new array)."""
        return frames * self.std[:, None, None] + self.mean[:, None, None]


@dataclass
class SequenceData:
    """Normalized frame array plus splits, statistics, extent and provenance."""

    frames: np.ndarray
    splits: dict
    norm: Normalization
    extent: tuple
    synthetic: bool
    source: str

    def dataset(self, split: str, history: int, future: int, stride: int = 1) -> "RDESequenceDataset":
        """Build a sliding-window dataset for one time-ordered split.

        Args:
            split: ``train``, ``val`` or ``test``.
            history: number of input frames per window.
            future: number of future frames per window.
            stride: window stride within the split.
        """
        return RDESequenceDataset(self.frames, self.splits[split], history, future, stride, split)


class RDESequenceDataset(Dataset):
    """Sliding windows over one split; windows never cross split boundaries."""

    def __init__(self, frames, bounds, history, future, stride, split):
        lo, hi = bounds
        if min(history, future, stride) < 1:
            raise ValueError("历史帧数、未来帧数和窗口步长必须为正")
        self.starts = range(lo, hi - history - future + 1, stride)
        if not self.starts:
            raise ValueError(f"{split} 集只有 {hi - lo} 个采样帧，至少需要 {history + future} 个"
                             f"（{history} 历史 + {future} 未来）")
        self.frames, self.history, self.future = frames, history, future

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index) -> dict:
        t = self.starts[index]
        end = t + self.history
        return {"x": torch.from_numpy(self.frames[t:end]),
                "y": torch.from_numpy(self.frames[t + 1:end + 1]),
                "y_future": torch.from_numpy(self.frames[end:end + self.future]),
                "start": t}


def _file_identity(path):
    if path is None:
        return None
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _cache_key(config, h5_path, coord_path):
    """Identity of everything that changes the cached samples."""
    return {
        "version": CACHE_VERSION,
        "h5": _file_identity(h5_path),
        "coord": _file_identity(coord_path),
        "dataset_key": config["dataset_key"],
        "layout": config["layout"],
        "variable_keys": None if config["variable_keys"] is None else list(config["variable_keys"]),
        "variables": list(config["variables"]),
        "spatial": None if config["spatial"] is None else list(config["spatial"]),
        "frame_stride": config["frame_stride"],
        "downsample": list(config["downsample"]),
        "split": list(config["split"]),
    }


def assert_cache_ready(path) -> None:
    """Fail early when a cache file or its metadata is missing (multi-process guard)."""
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise ValueError(f"缓存不存在或缺少元数据：{path}；请先运行 --build-cache")


def _load_cache(path, key, norm, split_fractions, *, rebuild):
    """Load and validate a preprocessed cache, or return None to trigger a rebuild."""
    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"缓存元数据损坏：{meta_path}（{exc}）；请用 --build-cache 重建") from exc
    if meta.get("version") != CACHE_VERSION:
        if rebuild:
            return None
        raise ValueError(f"缓存版本过旧：{meta_path}；请用 --build-cache 重建")
    if meta.get("key") != key:
        if rebuild:
            print(f"缓存与当前源文件或预处理配置不一致，重建：{path}", flush=True)
            return None
        raise ValueError("缓存与当前源文件或预处理配置不一致；请用 --build-cache 重建，"
                         "或删除缓存后重跑")
    missing_meta = {"mean", "std", "spatial", "splits", "extent", "synthetic", "source",
                    "frames_shape"} - meta.keys()
    if missing_meta:
        raise ValueError(f"缓存元数据缺键 {sorted(missing_meta)}；请用 --build-cache 重建")
    stored = Normalization.from_dict(meta)
    if norm is not None and (not np.allclose(stored.mean, norm.mean, atol=1e-6)
                             or not np.allclose(stored.std, norm.std, atol=1e-6)):
        raise ValueError("checkpoint 的归一化统计与缓存不一致；请核对数据配置或重建缓存")
    try:
        frames = np.load(path, mmap_mode="c")
    except (OSError, ValueError) as exc:
        raise ValueError(f"缓存文件无法读取：{path}（{exc}）；请用 --build-cache 重建") from exc
    if (frames.dtype != np.float32 or frames.ndim != 4 or frames.shape[1] != CHANNELS
            or list(frames.shape) != list(meta["frames_shape"])
            or list(frames.shape[-2:]) != list(meta["spatial"])
            or not np.isfinite(frames[:1]).all()):
        raise ValueError(f"缓存数组结构或首帧内容非法：{path}；请用 --build-cache 重建")
    splits = temporal_splits(len(frames), split_fractions)
    if {name: tuple(span) for name, span in meta["splits"].items()} != splits:
        raise ValueError(f"缓存时间切分 {meta['splits']} 与当前配置 {splits} 不一致；请重建")
    print(f"缓存命中：{path} {frames.shape}", flush=True)
    return SequenceData(frames, splits, stored, tuple(meta["extent"]), bool(meta["synthetic"]),
                        meta["source"])


def _write_cache(path, frames, key, norm, splits, extent, source) -> None:
    """Atomically write normalized frames and their metadata to the cache path."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def write_npy(pending):
        with open(pending, "wb") as stream:
            np.save(stream, frames)

    atomic_write(path, write_npy)
    meta = {
        "version": CACHE_VERSION, "key": key, "mean": norm.mean.tolist(), "std": norm.std.tolist(),
        "extent": list(extent), "splits": {name: list(span) for name, span in splits.items()},
        "spatial": list(frames.shape[-2:]), "synthetic": False, "source": source,
        "frames_shape": list(frames.shape),
    }
    write_json(path.with_suffix(".json"), meta)
    print(f"缓存已写入：{path} {frames.shape}", flush=True)


def prepare_data(config, *, seed, norm=None, save_synthetic=None,
                 rebuild_cache=False) -> SequenceData:
    """Build normalized sequence data, loading or writing the configured cache.

    Args:
        config: data section of the run configuration.
        seed: seed for synthetic fixtures.
        norm: pre-existing statistics (resume/evaluation) or None to fit on train.
        save_synthetic: optional HDF5 path to export a synthetic fixture.
        rebuild_cache: overwrite an incompatible cache instead of raising.

    Returns:
        A :class:`SequenceData` with normalized frames and time-ordered splits.
    """
    variables = config["variables"]
    if len(variables) != CHANNELS or len(set(variables)) != CHANNELS:
        raise ValueError("data.variables 必须按数据通道顺序配置 5 个互不相同的变量名")
    if (len(config["downsample"]) != 2
            or min(*config["downsample"], config["frame_stride"], config["chunk_frames"]) < 1):
        raise ValueError("降采样因子、帧间隔和 HDF5 分批读取大小必须为正")
    cache_path = None if config["cache"] is None else project_path(config["cache"])
    if config["synthetic"]:
        if cache_path is not None:
            raise ValueError("data.cache 只用于真实 HDF5 数据，合成序列不需要缓存")
        spatial = tuple(config["synthetic_shape"])
        if len(spatial) != 2 or min(*spatial, config["synthetic_frames"]) < 1:
            raise ValueError("合成序列长度和空间尺寸必须为正")
        frames, grid = synthetic_fields(config["synthetic_frames"], spatial, seed)
        if save_synthetic is not None:
            save_synthetic_fields(Path(save_synthetic), frames, grid)
        frames = np.ascontiguousarray(frames[::config["frame_stride"]])
        synthetic, source = True, "generated synthetic fixture (dimensionless)"
    else:
        if save_synthetic is not None:
            raise ValueError("--save-synthetic 仅适用于合成序列")
        path = project_path(config["h5"])
        coord_path = None if config["coord"] is None else project_path(config["coord"])
        key = _cache_key(config, path, coord_path)
        if cache_path is not None:
            hit = _load_cache(cache_path, key, norm, config["split"], rebuild=rebuild_cache)
            if hit is not None:
                return hit
        frames, grid, synthetic = _read_field_file(config, path)
        source = str(path)
    splits = temporal_splits(len(frames), config["split"])
    if norm is None:
        lo, hi = splits["train"]
        norm = Normalization.fit(frames[lo:hi], config["chunk_frames"])
    h, w = frames.shape[-2:]
    extent = grid_to_extent(grid, h, w)
    norm.normalize(frames)
    if cache_path is not None:
        _write_cache(cache_path, frames, key, norm, splits, extent, source)
    return SequenceData(frames, splits, norm, extent, synthetic, source)
