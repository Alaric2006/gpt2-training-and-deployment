# GPT-2 Medium (355M) 预训练配置：24 层 / 16 头 / 1024 维，finewebEDU 2.5B tokens
# 用法: python train.py config/train_gpt2_medium.py

# I/O
out_dir = 'out-gpt2-medium'
eval_interval = 2000
eval_iters = 200
save_interval = 2000   # 每 2000 步落盘 ckpt.pt（model/optimizer/iter_num/best_val_loss）
log_interval = 1
always_save_checkpoint = True
init_from = 'scratch'  # 若 out-gpt2-medium/ckpt.pt 已存在，train.py 会自动切换到续训

# data
dataset = 'finewebEDU'
gradient_accumulation_steps = 20
batch_size = 24
block_size = 1024

# model（355M）
n_layer = 24
n_head = 16
n_embd = 1024
dropout = 0.0
bias = False

# optimizer
learning_rate = 3e-4
max_iters = 7100         # 目标 ~3.5B tokens（预算收敛点），留算力给 SFT
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# learning rate decay
decay_lr = True
warmup_iters = 2000
lr_decay_iters = 7100    # 与 max_iters 对齐，最后 250 步做 LR 退火到 min_lr
min_lr = 3e-5            # ~= learning_rate/10

# system：bfloat16 兼容 3090（不支持 bf16 的老卡可改 float16 走 GradScaler）
dtype = 'bfloat16'
compile = True
