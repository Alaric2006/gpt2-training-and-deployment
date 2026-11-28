"""
train_sft.py —— 官方 nanoGPT(GPT-2 Medium 355M) 的指令微调，带 Loss Masking

用法:
    python train_sft.py                       # 自动从 out-gpt2-medium/ckpt.pt 起微调
    python train_sft.py --max_iters=1000      # 命令行可覆盖任意配置项

要点:
  1. 只对 "### Response:\\n" 之后的回答计算 loss，prompt 部分 target 置为 -1
     （官方 model.py 的 F.cross_entropy 使用 ignore_index=-1）
  2. 存盘/续训同样保留 model / optimizer / iter_num / best_val_loss
  3. bfloat16 + 梯度累积，4090/3090 都能跑
"""

import os
import sys
import time
import math
import signal
from contextlib import nullcontext

import numpy as np
import torch
import tiktoken

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# config（命令行 --key=value 可覆盖）
# I/O
out_dir = 'out-gpt2-medium-sft'
pretrained_ckpt = 'out-gpt2-medium/ckpt.pt'   # 预训练权重来源
eval_interval = 200
save_interval = 200
log_interval = 10
eval_iters = 20
# data
dataset = 'sft'
batch_size = 8
gradient_accumulation_steps = 4
block_size = 512
loss_mask = 1   # 1 = 只对回答算 loss；0 = 整段文本都算 loss（对照实验）
# optimizer
learning_rate = 3e-5      # 预训练 3e-4 的 10%
max_iters = 1000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
# lr schedule
decay_lr = True
warmup_iters = 50
lr_decay_iters = 1000
min_lr = 3e-6
# system
device = 'cuda'
dtype = 'bfloat16'
compile = True

for arg in sys.argv[1:]:
    assert arg.startswith('--') and '=' in arg, f"bad arg: {arg}"
    k, v = arg[2:].split('=', 1)
    if k not in globals():
        raise KeyError(f"unknown config key: {k}")
    cur = globals()[k]
    globals()[k] = type(cur)(eval(v)) if not isinstance(cur, str) else v
    print(f"overriding: {k} = {globals()[k]}")
# -----------------------------------------------------------------------------

# ---------------- Loss Masking ----------------
EOS_TOKEN = 50256
ENC = tiktoken.get_encoding("gpt2")
SEP_PATTERNS = [ENC.encode(s) for s in ("\n\n### Response:\n", "### Response:\n")]
LOOKBACK = 2048   # 回看长度 > 单样本最大长度(1024)，保证能判定窗口起点状态


def _answer_mask(seg):
    """逐 token 标记是否属于"AI 回答"（True=计算 loss）"""
    mask = [False] * len(seg)
    is_answer = False
    i, n = 0, len(seg)
    while i < n:
        if seg[i] == EOS_TOKEN:
            if is_answer:
                mask[i] = True          # 学会输出结束符
            is_answer = False
            i += 1
            continue
        hit = 0
        for pat in SEP_PATTERNS:        # 长模式优先
            if seg[i:i + len(pat)] == pat:
                hit = len(pat)
                break
        if hit:
            i += hit
            is_answer = True            # 分隔符本身不算 loss
            continue
        if is_answer:
            mask[i] = True
        i += 1
    return mask


def load_tokens(name):
    path = os.path.join('data', dataset, f'{name}.bin')
    arr = np.fromfile(path, dtype=np.uint16)
    print(f"loaded {path}: {len(arr):,} tokens")
    return torch.from_numpy(arr.astype(np.int64))


train_data = load_tokens('train')
val_data = load_tokens('val')


def get_batch(split):
    """返回 (x, y)：y 中 prompt 位置为 -1，cross_entropy 会忽略"""
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    xs, ys = [], []
    for i in ix:
        i = int(i)
        lo = max(0, i - LOOKBACK)
        seg = data[lo:i + block_size + 1].tolist()
        if loss_mask:
            keep = _answer_mask(seg)[i - lo + 1:]      # y[j] 预测 token i+1+j
        else:
            keep = [True] * block_size                 # 对照组：整段文本都计算 loss
        x = data[i:i + block_size]
        y = data[i + 1:i + 1 + block_size].clone()
        keep_t = torch.tensor(keep, dtype=torch.bool)
        if not keep_t.any():
            keep_t[-1] = True                           # 极端情况避免全 -1 导致 loss=nan
        y[~keep_t] = -1
        xs.append(x)
        ys.append(y)
    x = torch.stack(xs)
    y = torch.stack(ys)
    if device.startswith('cuda'):
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# ---------------- setup ----------------
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

stop_requested = False
def _request_stop(signum, frame):
    global stop_requested
    stop_requested = True
signal.signal(signal.SIGTERM, _request_stop)
signal.signal(signal.SIGINT, _request_stop)

# 模型：优先从 SFT 自己的 ckpt 续训，否则从预训练权重初始化
ckpt_path = os.path.join(out_dir, 'ckpt.pt')
if os.path.exists(ckpt_path):
    print(f"found {ckpt_path}, resuming SFT")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_args = checkpoint['model_args']
    model = GPT(GPTConfig(**model_args))
    model.load_state_dict(checkpoint['model'])
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
else:
    print(f"initializing from pretrained {pretrained_ckpt}")
    pre = torch.load(pretrained_ckpt, map_location=device)
    pre_args = pre['model_args']
    # 先用预训练时的 block_size 建模型（wpe 尺寸必须吻合），再裁剪到 SFT 的 block_size
    model_args = dict(n_layer=pre_args['n_layer'], n_head=pre_args['n_head'], n_embd=pre_args['n_embd'],
                      block_size=pre_args['block_size'], bias=pre_args['bias'],
                      vocab_size=pre_args['vocab_size'], dropout=0.0)
    model = GPT(GPTConfig(**model_args))
    sd = pre['model']
    sd = {k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd)
    if block_size < model_args['block_size']:
        model.crop_block_size(block_size)
        model_args['block_size'] = block_size
    iter_num = 0
    best_val_loss = 1e9
    checkpoint = None
model.to(device)
raw_model = model

scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if checkpoint is not None:
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None
if compile:
    model = torch.compile(model)


def save_ckpt(tag="", path=None):
    ckpt = {
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'model_args': model_args,
        'iter_num': iter_num,
        'best_val_loss': best_val_loss,
        'loss_mask': loss_mask,
    }
    path = path or os.path.join(out_dir, 'ckpt.pt')
    torch.save(ckpt, path + '.tmp')
    os.replace(path + '.tmp', path)
    print(f"saving checkpoint to {path} (iter_num={iter_num}, {tag})", flush=True)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


print(f"SFT start: iter_num={iter_num}, batch={batch_size}x{gradient_accumulation_steps}x{block_size} "
      f"= {batch_size*gradient_accumulation_steps*block_size:,} tok/step, lr={learning_rate}, loss_mask={loss_mask}")

X, Y = get_batch('train')
t0 = time.time()
while True:
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for pg in optimizer.param_groups:
        pg['lr'] = lr

    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            if iter_num > 0:
                # 单独存 best，避免被后续 periodic 覆盖（SFT 小数据极易过拟合）
                save_ckpt("best val", os.path.join(out_dir, 'ckpt_best.pt'))

    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        X, Y = get_batch('train')
        scaler.scale(loss).backward()
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        print(f"iter {iter_num}: loss {loss.item()*gradient_accumulation_steps:.4f}, lr {lr:.2e}, time {dt*1000:.0f}ms", flush=True)

    iter_num += 1
    if save_interval > 0 and iter_num % save_interval == 0:
        save_ckpt(f"periodic {save_interval}")
    if stop_requested:
        save_ckpt("signal stop")
        print(f"stopped by signal at iter_num={iter_num}", flush=True)
        break
    if iter_num > max_iters:
        save_ckpt("final")
        break
