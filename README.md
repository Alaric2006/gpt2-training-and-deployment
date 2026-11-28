# GPT-2 训练与本地部署

这个项目包含 Tiny Shakespeare 字符级 C2 实验、124M 与 355M GPT-2 子词预训练、355M Alpaca 指令微调，以及用于演示自训 FP16 权重的桌面程序。

![355M 模型本地运行截图](figures/fig5_app.png)

## 运行桌面程序

1. 下载本仓库源码，解压并在源码目录打开终端。
2. 从 [桌面与字符模型权重](https://github.com/Alaric2006/gpt2-training-and-deployment/releases/tag/v1.0.0) 下载 `gpt2_medium_sft_fp16.pt`，放在与 `app.py` 同一目录。
3. 在有 Tk 图形环境的 Python 中安装依赖并启动：

```bash
python -m pip install -r requirements-desktop.txt
python app.py
```

程序优先使用 PyTorch 可见的 CUDA 设备，否则使用 CPU。使用 GPU 需要适配本机的 PyTorch CUDA 构建。若首次运行分词器需要联网，请允许 tiktoken 获取词表文件。355M 权重加载后可输入英文单轮提示，例如 `What is the capital of France?`。

## 复现字符级实验

从同一 Release 下载 `c2-character-checkpoints.zip` 并解压到仓库根目录，确认存在 `checkpoints/char_4l_model.pt` 和 `checkpoints/char_6l_model.pt`。准备 CPU 评估环境后运行：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib
python scripts/eval_char.py --ckpt checkpoints/char_6l_model.pt --out rerun/char_6l_eval.json
python scripts/sample_char.py --ckpt checkpoints/char_4l_model.pt --out rerun/char_4l_samples.json
python scripts/make_figures.py
```

训练配置、原始日志、评估记录及来源说明见 [复现实验说明](REPRODUCIBILITY.md)。该目录下的日志和样本可直接阅读。

## 355M 完整训练检查点

原始预训练和 SFT 检查点保留了优化器状态。单个文件约 4.25 GB，可在 [355M 完整检查点 Release](https://github.com/Alaric2006/gpt2-training-and-deployment/releases/tag/v1.0.0-checkpoints) 获取分卷，并用 [合并脚本](scripts/join_checkpoint.py) 校验并还原。详见 [权重说明](355M权重说明.md)。

## 上游代码与数据

- [nanoGPT](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) 提供标准模型和训练框架，版权声明见 `licenses/nanoGPT-MIT.txt`。
- 124M 使用 [1GPU Speedrun](https://github.com/Deveraux-Parker/nanoGPT_1GPU_SPEEDRUN/tree/135bc07555d47b64223c03e3da0bc6571efc6f2a)，实验改动可见 `provenance/git_diff_speedrun.patch`。
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)、[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 和 [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) 为相关实验的数据来源。语料划分和哈希记录见 `data/`。
