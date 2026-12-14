# Swin Transformer + ConvLSTM 多步流场预测

模型对每帧运行共享的两级 Swin 编码器，再用 ConvLSTM 更新各层的 `(h, c)`，最后解码得到五通道二维场。测试时先输入真实历史窗口；最后一个历史帧的输出就是第 1 步预测，从第 2 步起回灌上一预测帧、沿用各层状态，不再读取真值或重复编码历史窗口。

## 环境与快速验证

使用 Python 3.9+，依赖 PyTorch、NumPy、h5py、Matplotlib 和 PyYAML。本机已验证 Python 3.11、PyTorch 2.6 的 CPU 路径；正式训练需要与 GPU 驱动匹配的 CUDA 版 PyTorch。

```bash
cd /home/work/users/hzl/ranshao
bash run_quick.sh
```

默认使用固定随机种子的无量纲合成序列，在 CPU 上训练 2 个 epoch（每轮最多 3 个训练和验证批次），从测试段滚动预测 10 步。结果保存到 `runs/quick/`。这只验证流程，不代表真实流场精度。脚本不会覆盖已有 checkpoint，重跑请指定新目录：

```bash
bash run_quick.sh runs/quick-recheck
bash run_quick.sh runs/quick-convlstm --set model.use_swin=false
```

第二条把 Swin 换成卷积编码器，保留 ConvLSTM 和解码器。它不是任务书提到的单步 U-Net 基线。

## 真实数据与正式运行

**`RDE_data_H2_coordinate.h5` 只有网格坐标**（`RDE_data_coordinate`，形状 `(2, 256, 1408)`），不是训练序列。下载任务书中独立的 `RDE_data_H2.h5`，保留坐标文件，将二者放在本目录。流场在其他位置时，用 `--h5` 指定该文件。

正式运行前按真实数据说明核对 `configs/full.yaml` 或用可重复的 `--set section.key=value` 覆盖：

| 配置 | 需要核对的内容 |
|---|---|
| `data.variables` | 主文件 `RDE_data_H2.h5` 为 `(953, 5, 256, 1408)`，按理想气体关系 `ch3/(ch0*ch4)≈340 J/(kg·K)` 推断通道为 `[rho, u, v, p, T]`（kg/m³、m/s、m/s、Pa、K）。ch1/ch2 哪个是 x 方向速度尚未确认，物理损失启用前必须核实。 |
| `data.dataset_key`、`data.layout` | 自动识别四维五通道字段，如 `TCHW` 或 `THWC`。多个候选键或轴长度相同导致歧义时，显式指定键和布局。 |
| `data.variable_keys` | 若五个变量分开存储，按 `data.variables` 顺序列出五个三维键。只有各键的末级名称与变量名一一匹配才会自动选取，不按字母排序猜测。 |
| `data.coord`、`data.spatial` | 坐标是可选的，缺失时用像素坐标；若原始尺寸并非 `(256, 1408)`，指定正确的坐标文件或在关闭坐标后显式设置 `[H,W]`。 |
| `eval.exit_y_index`、`eval.probe` | 都使用降采样后的下标；前者取该行沿宽度的均值，默认 `-1` 只是末行，并未证实为真实出口；探针默认是中心 `[y,x]`。 |
| `data.dt_seconds`、`data.metadata_verified` | 只有核实变量、单位、评估位置和采样口径后，才设置 `metadata_verified: true`；已知原始帧间隔时填写秒数。抽帧后的间隔为 `dt_seconds × frame_stride`。 |

```bash
python train.py --config configs/full.yaml --build-cache   # 可选：预建缓存
python train.py --config configs/full.yaml
python evaluate.py --checkpoint runs/full/checkpoints/best.pt
```

正式配置用 Adam、warmup 与余弦衰减，训练 300 个 epoch，默认预测 50 步。损失为归一化逐步 MSE 加可微的多步回灌 MSE；关闭 `loss.roll_weight` 可仅用逐步 MSE。可选连续性残差默认关闭，不是完整 Euler 约束，未核实数据单位和网格、时间间距前不要启用。

数据按时间顺序划分训练、验证、测试（默认 80/10/10），先分段再取窗，归一化统计只从训练段计算并随 checkpoint 保存。若测试段不足以容纳历史帧和指定推演步数，用 `--steps` 缩短；可用 `--start-offset`（相对测试段的采样帧偏移）换一个独立起点，重复评估时用新输出目录，例如：

```bash
python evaluate.py --checkpoint runs/full/checkpoints/best.pt \
  --steps 20 --start-offset 4 --out-dir runs/full/eval_offset4
```

如需接着训练，从原运行目录的 `checkpoints/last.pt` 续训。`train.epochs` 是总轮数，不是追加轮数；模型和数据处理配置保持不变。

```bash
python train.py --resume runs/full/checkpoints/last.pt
```

## 多卡（单机 DDP）

`configs/full.yaml` 默认带 `data.cache: cache/rde_128x704.npy`。5.2 GiB 的 gzip 数据只解压池化一次，之后所有进程用 memmap 共享，避免 N 个进程各解压一遍。

```bash
cd /home/work/users/hzl/ranshao
./run_ddp.sh                # 使用所有可见 CUDA 设备
./run_ddp.sh 4              # 指定 4 个进程
./run_ddp.sh 4 --set train.batch_size=2
```

脚本会先单进程 `--build-cache`（已存在且配置一致时直接命中），再用 `torchrun --standalone` 启动。也可以手动执行：

```bash
python train.py --config configs/full.yaml --build-cache
torchrun --standalone --nproc_per_node=4 train.py --config configs/full.yaml
```

说明：

- `train.batch_size` 和 `--limit-batches` 都是**每卡**口径，全局有效批 = `batch_size × 进程数`。多卡时显存不够应先降每卡批大小。
- 只有 rank 0 写 `checkpoints/`、`train_log.json`、`loss_curve.png`；损失用 all-reduce 后的全局值，各卡对 `best.pt` 的判定一致。
- 验证集样本数不能被卡数整除时，`DistributedSampler` 会补齐少量重复样本，日志会打印补齐数量；这批重复不计入单独的指标文件，只影响验证损失的小数位。
- 真实数据多卡前必须已有缓存；缺失时会在读数据前直接报错，不会让每个进程重新解压。缓存键包含源文件大小/修改时间、布局、通道、采样步长、池化因子和切分比例，改动任一项需重建。
- 单卡评估不变：`python evaluate.py --checkpoint runs/full/checkpoints/best.pt`。DDP 保存的是裸模型权重，没有 `module.` 前缀。
- 续训同样支持多卡：`torchrun --standalone --nproc_per_node=4 train.py --resume runs/full/checkpoints/last.pt`。续训时输出目录以 checkpoint 为准，避免 YAML 默认值把它改到别处。

没有 GPU 时可用 Gloo 验证同一套代码路径（2 个 CPU 进程）：

```bash
torchrun --standalone --nproc_per_node=2 train.py --config configs/quick.yaml \
  --synthetic --device cpu --set train.epochs=1 --limit-batches 2 --run-dir runs/ddp_cpu
```

这只能验证采样、梯度同步、汇总和写盘逻辑，**不能**验证 NCCL、显存或多卡加速。GPU 上先做 5 个 batch 的冒烟：

```bash
torchrun --standalone --nproc_per_node=2 train.py --config configs/full.yaml \
  --limit-batches 5 --set train.epochs=1 --run-dir runs/gpu_ddp_check
```

若报 NCCL 初始化失败，先确认每张卡都在 `CUDA_VISIBLE_DEVICES` 内、驱动与 `torch.cuda.nccl.version()` 匹配；显存不足时降低每卡批大小或增大 `data.downsample`。

## 输出怎么看

- `loss_curve.png`、`train_log.json`：训练和验证目标损失；`checkpoints/best.pt` 按验证损失选择，`last.pt` 用于续训。
- `eval/rollout_fields_step*.png`：指定步长下五通道的真值、预测和绝对误差。同一步同一变量的真值、预测共用色标。
- `eval/metrics.json`、`eval/mse_vs_step.png`：归一化全场 MSE 用于跨步比较；反归一化后的 MSE 按变量分别给出，单位是该变量原单位的平方，不混合不同量纲。
- `eval/exit_pressure_temperature.png`、`eval/period_fft.png`：截面均值曲线及压力探针频谱。周期默认以采样帧计；不足以判定主峰时输出 `null` 并记录原因，10 步冒烟不会给出周期。单位、位置尚未核实或数据是合成的，不作物理解释。
- `eval/predictions.npz`：反归一化的 `pred` 和 `truth`（`steps, channels, H, W`），附原始帧/采样帧索引；`eval/analysis.md` 区分观测误差和可能原因。一个测试窗口不能证明长时稳定性；与单步 U-Net 的比较需要在相同数据、分辨率和窗口上另外评估该基线。

## 常见问题

- **找不到流场或只给了坐标文件**：放入 `RDE_data_H2.h5`，或用 `--h5` 指向包含五通道时序的文件。布局识别失败时按报错给出的键和形状核对配置。
- **没有 CUDA / 显存不足**：用 quick 验证流程。GPU 上可先减小批大小（若大于 1）、历史长度、模型宽度或训练回灌步数，也可增大 `data.downsample` 的池化因子（必须整除原始网格）。改变数据尺度或模型配置要开启新训练，不能直接用于旧 checkpoint。真实数据分块读取，但降采样后的全序列仍驻留主存；主存不足可减少抽取帧数或进一步降采样。
- **只想验证真实数据接入**：用 `python train.py --config configs/quick.yaml --h5 <流场路径> --run-dir runs/data_check --limit-batches 1`。这只检查读文件、建窗和小批次训练，不是正式结果。
- **缓存报错**：`缓存与当前源文件或预处理配置不一致` 表示数据或预处理配置变了，重新执行 `--build-cache`；`缓存元数据损坏` 或 `.npy` 读取失败时删除 `cache/` 下对应文件后重建。缓存默认占盘约 1.7 GB（`downsample [2,2]`）。
