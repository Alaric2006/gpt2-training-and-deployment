# C2 小型字符级 GPT 实验包

本包对应大作业二 C 挑战的 C2 路线：从随机初始化训练一个小型字符级 decoder-only GPT，完成训练、验证、测试、生成和一组受控对照。主实验是 Tiny Shakespeare；另附此前完成的 GPT-2 355M 预训练、Alpaca SFT 与本地部署作为扩展实验。

## 1. 环境

原始训练环境（云端）：

- Python 3.12
- PyTorch 2.5.0 + CUDA 12.4
- tiktoken 0.14.0、numpy 2.1.3、datasets 3.6.0、pyarrow 26.0.1
- RTX 4090 48GB（355M 预训练）；字符模型在 4090 上单步约 16.5 ms
- 依赖见 `requirements.txt`

仅评估、生成和重画曲线时，可在独立 Python 环境使用 CPU 版 PyTorch：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib
```

脚本会自动选择可用的 CUDA 或 CPU。CPU 复评记录见第 7 节，原训练环境见 `provenance/pip_freeze.txt`。

所有命令都在**解压后的包根目录**执行（即能看到 `README.md`、`scripts/`、`data/` 的那一层）。

## 2. 字符级主实验

数据已经放在 `data/shakespeare_char/`：Tiny Shakespeare 1,115,394 字符，按连续 90/5/5 划分为 1,003,854 / 55,770 / 55,770。训练数据确定了 65 个字符的词表，验证和测试均未出现词表外字符（`data/shakespeare_char/split.json` 记录了来源 URL、源文件 SHA256、各分区字符数与 `split_protocol`）。重新生成数据：

```bash
python scripts/prepare_char.py --out-dir data/shakespeare_char
```

`scripts/model.py` 与 `scripts/configurator.py` 是从本机 `cloud_recovery_20261127/root/nanoGPT/` 原样复制的 nanoGPT 模型定义与命令行配置器（即训练时云端 `/root/nanoGPT` 下的同一份文件），补入本包后 `train_char.py` / `eval_char.py` / `sample_char.py` 不再依赖外部仓库路径。

训练 6 层主模型（总参数 = 可训练参数 = 10,745,088）：

```bash
python scripts/train_char.py \
  --dataset=shakespeare_char --out_dir=out-char-6l-best \
  --n_layer=6 --n_head=6 --n_embd=384 --block_size=256 \
  --batch_size=64 --gradient_accumulation_steps=1 \
  --max_iters=4000 --lr_decay_iters=4000 --warmup_iters=100 \
  --min_lr=1e-4 --learning_rate=1e-3 --dropout=0.2 --bias=False \
  --eval_interval=250 --eval_iters=100 --log_interval=50 \
  --always_save_checkpoint=False --save_interval=0 \
  --compile=False --dtype=bfloat16 --device=cuda
```

4 层对照只把 `--n_layer=6` 改为 `--n_layer=4`，`out_dir` 改为 `out-char-4l-best`，其余完全相同。

评估训练/验证/测试集并生成固定样本（`--ckpt` 直接指向包内权重；`--data-dir` 默认就是 `data/shakespeare_char`，可省略）：

```bash
python scripts/eval_char.py \
  --ckpt checkpoints/char_6l_model.pt \
  --out rerun/char_6l_eval.json
```

批量生成 6 组固定样本：

```bash
python scripts/sample_char.py \
  --ckpt checkpoints/char_6l_model.pt \
  --out rerun/char_6l_samples.json
```

重画曲线（读 `logs/char_*_best.log` 与 `results/*.json`，输出到 `figures/`）：

```bash
python scripts/make_figures.py
```

主结果：6 层 val loss 1.3790、test loss 1.5396、test PPL 4.662；4 层 val 1.3788、test 1.5771、PPL 4.841。日志见 `logs/char_6l_best.log`、`logs/char_4l_best.log`，曲线见 `figures/fig_char_curves.png`。

评估口径：每个分区单独按 `block_size=256` 不重叠切窗（stride=256），窗口末尾不足 `block_size+1` 的尾段丢弃，因此 train/val/test 的有效 token 分别为 1,003,776 / 55,552 / 55,552（原始字符数 1,003,854 / 55,770 / 55,770）；loss 为按有效目标 token 加权的交叉熵总和除以总 token 数，perplexity = exp(loss)，使用自然对数。这与训练期间每隔 250 步用 100 个随机 batch 抽样的验证 loss 是两种不同口径，两者不可直接互换。


## 3. 355M 扩展实验

以下命令需要包外的大权重与 SFT 数据，字符级必做项不依赖它们：

- 预训练权重、SFT 最佳权重和 FP16 推理权重的文件名、用途与校验值见 `355M权重说明.md`。
- SFT 数据：`data/sft/{train,val}.bin`（Alpaca 处理结果，未放进压缩包）
- 355M 同源评估集：`data/finewebEDU_test/test.bin`（5M token，由 `shard_00050.parquet` 在训练结束后构建，SHA256 见同目录 meta）。原训练文档清单不完整，无法确认语料是否重叠。

`scripts/eval_lm.py` 和 `scripts/eval_sft.py` 使用包内模型定义，并自动选择设备。SFT 对照训练脚本的完整复现仍需要相应的权重、Alpaca 二进制数据和训练设备：

```bash
python scripts/eval_lm.py --ckpt out-gpt2-medium/ckpt.pt \
  --data data/finewebEDU_test/test.bin --out eval_heldout/test_355m.json --batch-size 8
```

结果：test loss 3.0920、perplexity 22.02（4,999,168 个有效 token）。

SFT 受控对照使用 `scripts/train_sft_ablation.py`，只改 `--loss_mask=1`（只对回答算 loss）或 `--loss_mask=0`（整段文本算 loss），其余相同：

```bash
python scripts/train_sft_ablation.py --out_dir=out-sft-ablation-answer \
  --max_iters=600 --lr_decay_iters=600 --warmup_iters=50 \
  --eval_interval=50 --save_interval=100 --log_interval=20 --loss_mask=1

python scripts/train_sft_ablation.py --out_dir=out-sft-ablation-full \
  --max_iters=600 --lr_decay_iters=600 --warmup_iters=50 \
  --eval_interval=50 --save_interval=100 --log_interval=20 --loss_mask=0
```

两组训练日志里的 val loss 统计口径不同，不能直接比较；统一评估脚本 `scripts/eval_sft.py` 在同一个验证集上同时计算回答 token 和全文本 token 的 loss。结果见 `results/sft_eval_*.json`。


## 4. 文件说明

- `scripts/`：数据准备、字符训练、字符评估、355M 评估、SFT 对照与统一评估
- `configs/`：字符模型配置、355M 配置
- `logs/`：字符训练、SFT 对照、355M 预训练/SFT 原始日志
- `figures/`：报告使用的曲线与对照图
- `samples/`：固定 seed 的字符生成样本与 SFT 输出示例
- `results/`：test loss、perplexity 与 SFT 对照 JSON
- `checkpoints/`：字符 6 层和 4 层 best state_dict（43MB / 29MB）
- `data/`：Tiny Shakespeare 划分文件、355M held-out test.bin
- `provenance/`：pip freeze、git commit 与本人改动 diff

## 5. 已知限制

- 355M 预训练第 6000 步验证 loss 最低（3.1851），但脚本只保留一个 `ckpt.pt`，第 7101 步最终保存覆盖了它；测试使用第 7101 步权重，报告中已如实说明。
- 第一轮 SFT 第 400 步的最佳权重原先被第 2000 步覆盖；本包使用第二轮第 550 步 `ckpt_best.pt` 作为 SFT best。用相同数据和种子重跑第一轮 2000 步后，best 在第 250 步（val 2.1090），但统一全验证集 answer loss 2.1412，反而不如第二轮 550 步的 2.1121，因此没有替换最终模型；重跑日志见 `logs/sft_round1_rebuild.log`。
- 355M 第 50 分片的评估文件在训练后构建。现存记录不足以核实它与训练文档的重叠情况，结果按同源评估解读。
- 字符模型只跑了一个随机种子，6 层与 4 层的测试差距不能当作稳定结论；字符级语料只有约 1MB，过拟合明显。

## 6. 代码来源与 AI 辅助

字符模型和 355M 都基于 nanoGPT；nanoGPT commit `3adf61e`，1GPU speedrun commit `135bc07`。项目改动包括自动续训、定期保存、信号停止、SFT loss mask、`loss_mask` 对照开关、字符级数据划分与评估脚本。AI 辅助用于代码修改、报错排查、复现验证和报告整理。原始 CUDA 运行记录与后续 CPU 复评文件分别保存。

`scripts/model.py`、`scripts/configurator.py` 两个文件是 nanoGPT 原始文件（未改动），本轮从本机留存的云端快照 `cloud_recovery_20261127/root/nanoGPT/` 复制进包，用于让解压后的训练/评估脚本可以独立运行。

## 7. 复现验证记录（本轮新增）

环境：Windows 11 + PowerShell，Python 3.11.18（conda env `dsforge`）、PyTorch 2.15.0+cpu、numpy 2.4.6、matplotlib 3.11.2，本机无 CUDA 可用。命令均在包根目录执行。

| 命令 | 结果 | 说明 |
| --- | --- | --- |
| `python scripts/eval_char.py --ckpt checkpoints/char_6l_model.pt --out results/recheck_char_6l_cpu.json` | train 1.09598 / val 1.37897 / test 1.53951，PPL 2.9921 / 3.9708 / 4.6623，tokens 1,003,776 / 55,552 / 55,552 | 与 `results/char_6l_eval.json`（RTX 4090 + bf16 autocast）的记录 1.09602 / 1.37897 / 1.53955 在 5e-5 内一致 |
| `python scripts/eval_char.py --ckpt checkpoints/char_4l_model.pt --out results/recheck_char_4l_cpu.json` | train 1.03480 / val 1.37878 / test 1.57716，PPL 2.8146 / 3.9701 / 4.8412 | 与 `results/char_4l_eval.json` 的 1.03484 / 1.37877 / 1.57713 在 5e-5 内一致 |
| `python scripts/make_figures.py` | 重新生成 `figures/fig_char_curves.png`(110,343 B)、`figures/fig_char_test_and_sft.png`(78,238 B) | 与包内原图字节大小相同，说明曲线可由 `logs/` + `results/` 直接重画 |
| `python scripts/train_char.py --dataset=shakespeare_char --out_dir=<临时目录> --n_layer=2 --n_head=2 --n_embd=64 --block_size=64 --batch_size=2 --max_iters=2 --lr_decay_iters=2 --warmup_iters=1 --eval_interval=1 --eval_iters=2 --log_interval=1 --compile=False --dtype=float32 --device=cpu --always_save_checkpoint=False --save_interval=0` | step 0 train 4.1854 / val 4.1831 → step 2 train 4.0221 / val 4.0418，正常落盘 `ckpt.pt` | 仅验证训练入口（配置解析、数据读取、前向/反向/优化器、保存）可跑通，2 步的 loss 不构成任何实验结论 |

推理采样不是逐字节可复现：`samples/char_*_samples.json` 是 RTX 4090 + bf16 下的原始记录，同一 seed 在 CPU/fp32 下会因数值差异抽到不同 token，比对时应以 loss/PPL 为准，生成文本只作定性对照。

`figures/fig_355m_pretrain.png` 的原始绘图脚本没有留存，本轮按 `logs/train_medium.log` 的原始记录补写了 `fig_355m_pretrain()`，输出 `figures/fig_355m_pretrain_regen.png`（训练 loss 为每次记录的单步值，验证点为 2000/4000/6000 步的 3.5614 / 3.2865 / 3.1851）。原图保留不动，报告如需替换应确认两张图数值一致。

## 8. 证据边界与缺口（本轮核查结论）

已核实：

- 字符级两个 checkpoint 分别是第 1750 步（6 层，best val 1.38087）和第 2750 步（4 层，best val 1.37610）；权重文件内含 `model_args / iter_num / best_val_loss`，可自证。
- 参数量 10,745,088 / 7,204,608 由权重张量求和得到，与日志 "decayed + non-decayed" 两行一致；`wte` 与 `lm_head` 共享同一张量，不能各计一次。
- `data/shakespeare_char/{train,val,test}.bin` 的 SHA256 与 `split.json` 记录逐字节一致；词表 65，val/test 无未见字符（`unseen_in_val_test` 为空，也没有 `<unk>`）。
- 355M 第一轮 SFT 的逐次验证记录在 `logs/train_wrapup.log`（阶段 3），400 步 val 2.1166、2000 步 val 2.3375、末步 train 1.1933；没有单独的 SFT 一轮日志文件。
- 355M 中断前最近一次存档在第 6600 步，日志继续记到第 6802 步后中断；续训从第 6600 步重跑，最终保存到第 7101 步。

仍无法补齐：

1. 第 6000 步的最佳验证权重已被第 7101 步同名 `ckpt.pt` 覆盖，`test_355m.json` 的 3.0920 对应第 7101 步权重；`best_val_loss=3.18508` 只是第 6000 步留下的元数据，不能当作 7101 步权重的验证值。
2. 355M 没有独立测试集上的 SFT 评价：`eval_sft.py` 用的是 Alpaca 验证集，属于同一来源的留出样本，不是新分布测试集。
3. 预训练语料总量没有权威记录（`cloud_recovery_20261127/data_stats.txt` 只有不完整的文件计数与两行大小），因此无法核实 3.49B tokens 相对语料是否为多遍训练。
4. `shard_00050.parquet` 是否曾被转成训练分片没有记录（`prepare_more.py` 按文件名排序消耗 `parquet_more/` 下的全部 shard），只能确认它没有参与验证与模型选择，不能百分之百排除文档级重叠。
5. 历史训练的墙钟总时长与峰值显存：日志只记录单步耗时、MFU，没有总耗时与显存峰值；字符模型的用时只能由"每 50 步记录的 dt 中位数 × 步数 + 评估额外开销"估算（6 层约 93 秒、4 层约 66 秒，不含进程启动与数据加载）。
6. 355M 系列大权重的交付状态和校验信息见 `355M权重说明.md`。


