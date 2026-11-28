"""
GPT-2 本地桌面聊天程序（CustomTkinter + PyTorch + tiktoken）

主用权重：gpt2_medium_sft_fp16.pt（355M 参数，标准 nanoGPT 结构，SFT best）。
兼容旧权重：gpt2_124m_final_2.5B.pt（124M，speedrun 自定义结构）。

- 标准结构来自 _remote/nanoGPT_model.py，按 ckpt 里的 model_args 动态构建
- SFT 模型使用 Alpaca 指令模板构造输入，生成到 <|endoftext|> 即停
"""

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

import customtkinter as ctk
import tiktoken
import torch
import torch.nn.functional as F
from torch import Tensor, nn

torch.set_float32_matmul_precision("high")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_remote"))
from nanoGPT_model import GPT as GPTStd, GPTConfig as GPTStdConfig  # noqa: E402

CKPT_FILE = os.path.join(HERE, "gpt2_medium_sft_fp16.pt")
LEGACY_CKPT = os.path.join(HERE, "gpt2_124m_final_2.5B.pt")
ICON_FILE = os.path.join(HERE, "app_icon.ico")

MODEL_KIND = "sft"       # sft = 标准 nanoGPT；legacy = 124M speedrun 自定义结构
BLOCK_SIZE = 512
SFT_TEMPLATE = ("Below is an instruction that describes a task.\n\n"
                "### Instruction:\n{q}\n\n### Response:\n")

# 用 pythonw.exe（桌面快捷方式）启动时没有控制台，sys.stdout 为 None，
# print 会抛异常，这里兜底到空设备
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

EOT = 50256              # 训练时的文档分隔符，掩码逻辑依赖该值
VOCAB = 50304            # 词表按 128 对齐，50257~50303 为未训练的空槽位
WINDOW = 1792            # 旧 124M 模型的注意窗（attn_blocksize）
MAX_CONTEXT = 512        # 每次前向喂入的最大 token 数（SFT 模型 block_size）
MAX_NEW_TOKENS = 160
TEMPERATURE = 0.7
TOP_K = 50
REPETITION_PENALTY = 1.15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ---------------------------------------------------------------------------
# 模型结构（照抄训练脚本，仅注意力实现改为 SDPA）
# ---------------------------------------------------------------------------
def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))


class CastedLinear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.zero_()

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Rotary(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim = dim
        self.base = base
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).float()
            inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=x.device).float() / self.dim))
            freqs = torch.outer(t, inv_freq)
            self.cos_cached = freqs.cos().to(x.dtype)
            self.sin_cached = freqs.sin().to(x.dtype)

        cos, sin = self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]
        d = x.shape[3] // 2
        return torch.cat([x[..., :d] * cos + x[..., d:] * sin,
                          x[..., :d] * (-sin) + x[..., d:] * cos], 3).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = 1  # MQA
        self.head_dim = config.n_embd // config.n_head

        self.c_q = CastedLinear(config.n_embd, config.n_embd)
        self.c_k = CastedLinear(config.n_embd, self.n_kv_head * self.head_dim)
        self.c_v = CastedLinear(config.n_embd, self.n_kv_head * self.head_dim)
        self.val_proj = CastedLinear(config.n_embd, self.n_kv_head * self.head_dim)

        with torch.no_grad():
            std = 0.5 * (config.n_embd ** -0.5)
            bound = (3 ** 0.5) * std
            self.c_q.weight.uniform_(-bound, bound)
            self.c_k.weight.uniform_(-bound, bound)
            self.c_v.weight.uniform_(-bound, bound)
            self.val_proj.weight.uniform_(-bound, bound)

        self.lamb = nn.Parameter(torch.tensor(0.5))
        self.rotary = Rotary(self.head_dim)
        self.c_proj = CastedLinear(config.n_embd, config.n_embd)
        self.attn_gate = CastedLinear(12, config.n_head)

    def forward(self, x, v1, attn_mask, attn_scale=0.1):
        B, T = x.size(0), x.size(1)
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value embedding injection
        if v1 is None:
            v1 = v
        else:
            if v1.size(-1) != self.head_dim:
                v1 = self.val_proj(v1).view(B, T, self.n_kv_head, self.head_dim)

        v = (1 - self.lamb) * v + self.lamb * v1

        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)

        # flex_attention 的等价替换：SDPA（MQA → 手工复制 KV 头）
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if k.size(1) != q.size(1):
            rep = q.size(1) // k.size(1)
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=attn_scale,
            is_causal=(attn_mask is None),
        )
        y = y.transpose(1, 2).contiguous()

        gate = torch.sigmoid(self.attn_gate(x[..., :self.attn_gate.weight.size(-1)])).unsqueeze(-1)
        y = y * gate
        y = y.view(B, T, -1)
        return self.c_proj(y), v1


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.c_fc = CastedLinear(dim, 4 * dim)
        self.c_proj = CastedLinear(4 * dim, dim)
        with torch.no_grad():
            self.c_fc.weight.uniform_(-(3 ** 0.5) * (0.5 * dim ** -0.5),
                                     (3 ** 0.5) * (0.5 * dim ** -0.5))

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config) if layer_idx not in [0, 7] else None
        self.mlp = MLP(config.n_embd) if layer_idx != 0 else None
        self.lambdas = nn.Parameter(torch.tensor([1., 0.]))

    def forward(self, x, v1, x0, attn_mask, attn_scale):
        x = self.lambdas[0] * x + self.lambdas[1] * x0
        if self.attn is not None:
            x1, v1 = self.attn(norm(x), v1, attn_mask, attn_scale)
            x = x + x1
        if self.mlp is not None:
            x = x + self.mlp(norm(x))
        return x, v1


@dataclass
class GPTConfig:
    vocab_size: int = VOCAB
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768


def build_attn_mask(idx: Tensor, attn_blocksize: int):
    """仓库 create_block_mask 的等价实现：文档隔离 + 因果 + 滑窗，返回 bool 掩码。

    上下文里没有 EOT 且长度未超过窗口时返回 None，让 SDPA 走 is_causal 快路径。
    """
    S = idx.size(0)
    has_eot = bool((idx == EOT).any())
    if not has_eot and S <= attn_blocksize:
        return None
    docs = (idx == EOT).cumsum(0)
    q = torch.arange(S, device=idx.device)
    mask = ((q[:, None] >= q[None, :])
            & (docs[:, None] == docs[None, :])
            & ((q[:, None] - q[None, :]) < attn_blocksize))
    return mask[None, None]


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_encoder_layers = config.n_layer // 2
        self.num_decoder_layers = config.n_layer - self.num_encoder_layers
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers))

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        ))

        self.lm_head = CastedLinear(config.n_embd, config.vocab_size)
        self.smear_gate = CastedLinear(12, 1)
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(config.vocab_size, config.n_embd) for _ in range(3)]
        )
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.5 * torch.ones(1))

    def forward(self, idx, attn_blocksize):
        """推理用前向：与训练版同构，最后返回 logits 而不是 loss。"""
        attn_mask = build_attn_mask(idx, attn_blocksize)

        x = self.transformer.wte(idx[None])
        smear_gate_out = self.smear_lambda * torch.sigmoid(
            self.smear_gate(x[:, 1:, :self.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:, :1], x[:, 1:] + smear_gate_out * x[:, :-1]], dim=1)
        x = norm(x)
        x0 = x
        v1 = None

        ve = [value_embed(idx) for value_embed in self.value_embeds]
        ve_list = [None, ve[1], ve[2]] + [None] * (len(self.transformer.h) - 6) + [ve[0], ve[1], ve[2]]

        skip_connections = []
        x_backout = None
        backout_layer = 8

        # Encoder pass
        for i in range(self.num_encoder_layers):
            if ve_list[i] is not None and v1 is None:
                v1 = ve_list[i][None]
            x, v1 = self.transformer.h[i](x, v1, x0, attn_mask, 0.1)
            skip_connections.append(x)
            if i == backout_layer:
                x_backout = x

        # Decoder pass (with U-Net skips)
        for i in range(self.num_decoder_layers):
            layer_idx = self.num_encoder_layers + i
            x = x + self.skip_weights[i] * skip_connections.pop()
            if ve_list[layer_idx] is not None and v1 is None:
                v1 = ve_list[layer_idx][None]
            x, v1 = self.transformer.h[layer_idx](x, v1, x0, attn_mask, 0.1)
            if layer_idx == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda * x_backout

        logits = 30 * torch.tanh(self.lm_head(norm(x)) / 30)
        return logits


# ---------------------------------------------------------------------------
# 采样（流式：每步 yield 一个 token）
# ---------------------------------------------------------------------------
def stream_generate(model, idx, kind=MODEL_KIND, max_new_tokens=MAX_NEW_TOKENS, window=WINDOW,
                    temperature=TEMPERATURE, top_k=TOP_K,
                    repetition_penalty=REPETITION_PENALTY, stop_flag=None):
    """逐 token 生成。inference_mode 必须写在生成器内部，装饰器对生成器函数无效。"""
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if stop_flag is not None and stop_flag.is_set():
                break

            if kind == "sft":
                logits, _ = model(idx[None])
                logits = logits[0, -1].float()
            else:
                logits = model(idx, window)[0, -1].float()

            # 50257~50303 是未训练的空槽位，直接屏蔽，避免蹦出乱码字节
            logits[50257:] = -float("inf")

            if repetition_penalty > 1.0:
                seen = torch.unique(idx)
                penalized = logits[seen]
                logits[seen] = torch.where(penalized > 0,
                                           penalized / repetition_penalty,
                                           penalized * repetition_penalty)

            logits = logits / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            tok = int(nxt)
            if tok == EOT:
                break
            idx = torch.cat([idx, nxt.view(1)], dim=0)
            yield tok


# ---------------------------------------------------------------------------
# 界面
# ---------------------------------------------------------------------------
FONT = "Microsoft YaHei UI"


class ChatApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.model = None
        self.enc = tiktoken.get_encoding("gpt2")
        self.busy = False
        self.events = queue.Queue()
        self.bubbles = []                 # 所有消息 label，窗口缩放时重算换行宽度
        self._resize_job = None

        ctk.set_appearance_mode("dark")
        self.title("GPT-2 Medium 355M · 本地对话")
        if os.path.exists(ICON_FILE):
            try:
                self.iconbitmap(ICON_FILE)
            except Exception:
                pass
        self.geometry("920x700")
        self.minsize(720, 520)
        self.configure(fg_color="#0F1115")

        self._build_ui()
        self.after(40, self._drain_events)
        threading.Thread(target=self._load_model, daemon=True).start()

    # ---------------- 布局 ----------------
    def _build_ui(self):
        header = ctk.CTkFrame(self, height=64, corner_radius=0, fg_color="#151821")
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="GPT-2 Medium 355M  ·  本地对话",
                     font=(FONT, 18, "bold"), text_color="#EDEFF5").pack(side="left", padx=20)

        self.status = ctk.CTkLabel(header, text="正在加载模型…",
                                   font=(FONT, 12), text_color="#7C8598")
        self.status.pack(side="right", padx=20)

        self.chat = ctk.CTkScrollableFrame(self, fg_color="#0F1115", corner_radius=0)
        self.chat.pack(fill="both", expand=True)
        # add="+" 不能省：CTkScrollableFrame 自己用 <Configure> 更新 canvas 的 scrollregion，
        # 直接 bind 会把它的回调顶掉，导致整个聊天区无法滚动
        self.chat.bind("<Configure>", self._on_chat_resize, add="+")
        # 默认每格只滚 20 像素，聊天记录很长时会显得“滚不动”，加大到 60 像素
        self.chat._parent_canvas.configure(yscrollincrement=3)

        bottom = ctk.CTkFrame(self, fg_color="#151821", corner_radius=0)
        bottom.pack(fill="x", padx=0, pady=0)

        self.input = ctk.CTkTextbox(bottom, height=92, wrap="word",
                                    font=(FONT, 14), fg_color="#1E2230",
                                    border_width=0, corner_radius=12,
                                    text_color="#E8EBF2")
        self.input.pack(side="left", fill="both", expand=True, padx=(16, 10), pady=14)
        self.input.bind("<Return>", self._on_return)
        self.input.bind("<Shift-Return>", lambda e: None)

        self.send_btn = ctk.CTkButton(bottom, text="发送", width=100, height=44,
                                      corner_radius=12, font=(FONT, 14, "bold"),
                                      fg_color="#2F6BFF", hover_color="#2558D8",
                                      command=self.on_send)
        self.send_btn.pack(side="right", padx=(0, 16), pady=14)

        self.after(200, self.input.focus_set)

    # ---------------- 模型加载（后台线程） ----------------
    def _load_model(self):
        global MODEL_KIND, BLOCK_SIZE, MAX_CONTEXT
        try:
            t0 = time.time()
            print("=" * 68, flush=True)
            print(f"[torch ] {torch.__version__} | cuda_available={torch.cuda.is_available()}", flush=True)
            if DEVICE == "cuda":
                name = torch.cuda.get_device_name(0)
                gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
                print(f"[cuda  ] {name} ({gb:.1f} GB)", flush=True)
            print(f"[device] device='{DEVICE}' dtype={DTYPE}", flush=True)

            ck_path = CKPT_FILE if os.path.exists(CKPT_FILE) else LEGACY_CKPT
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and "model_args" in ck:
                # 标准 nanoGPT 结构（medium 预训练 / SFT）
                MODEL_KIND = "sft"
                args = ck["model_args"]
                model = GPTStd(GPTStdConfig(**args))
                model.load_state_dict(ck["model"])
                BLOCK_SIZE = args["block_size"]
                MAX_CONTEXT = BLOCK_SIZE
                print(f"[load  ] {os.path.basename(ck_path)} | model_args={args}", flush=True)
                print(f"[load  ] iter={ck.get('iter_num')} best_val={float(ck.get('best_val_loss') or 0):.4f}", flush=True)
            else:
                # 旧 124M speedrun 自定义结构
                MODEL_KIND = "legacy"
                model = GPT(GPTConfig())
                missing, unexpected = model.load_state_dict(ck, strict=False)
                print(f"[load  ] state_dict={len(ck)} 缺失={len(missing)} 多余={len(unexpected)}", flush=True)

            model = model.to(DTYPE).to(DEVICE).eval()
            n_param = sum(p.numel() for p in model.parameters())
            print(f"[model ] {n_param / 1e6:.2f} M 参数, {next(model.parameters()).dtype}, "
                  f"device={next(model.parameters()).device}, 载入 {time.time() - t0:.1f}s", flush=True)

            # 预热：首次前向包含 cuBLAS/cuDNN 初始化，提前做掉避免第一句话卡顿
            if DEVICE == "cuda":
                warm = torch.tensor(self.enc.encode("Hello"), dtype=torch.long, device=DEVICE)
                if MODEL_KIND == "sft":
                    _ = model(warm[None])
                else:
                    _ = model(warm, WINDOW)
                torch.cuda.synchronize()
                print(f"[warm  ] 预热完成, 显存占用 {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB", flush=True)

            self.model = model
            dtype_name = str(DTYPE).replace("torch.", "")
            self.events.put(("ready", f"{DEVICE} · {dtype_name} · {n_param / 1e6:.0f}M 参数"))
        except Exception as e:  # 加载失败时把原因显示在标题栏，方便排查
            import traceback
            traceback.print_exc()
            self.events.put(("error", f"模型加载失败: {e}"))

    # ---------------- 交互 ----------------
    def _on_return(self, event):
        if event.state & 0x0001:      # Shift+Enter 换行
            return None
        self.on_send()
        return "break"

    def on_send(self):
        if self.busy or self.model is None:
            return
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        self.input.delete("1.0", "end")

        self._add_bubble("user", text)

        self.busy = True
        self.send_btn.configure(state="disabled", text="生成中")
        self.status.configure(text="生成中…")
        self.reply_label = self._add_bubble("assistant", "…")

        threading.Thread(target=self._generate, args=(text,), daemon=True).start()

    def _generate(self, prompt):
        try:
            text_in = SFT_TEMPLATE.format(q=prompt) if MODEL_KIND == "sft" else prompt
            keep = max(16, MAX_CONTEXT - MAX_NEW_TOKENS)
            ids = self.enc.encode(text_in)[-keep:]
            idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)

            buf = bytearray()
            shown = ""
            n_tok = 0
            t0 = time.time()
            for tok in stream_generate(self.model, idx):
                buf += self.enc.decode_single_token_bytes(tok)
                n_tok += 1
                text = buf.decode("utf-8", "replace").lstrip()
                while text.endswith("\ufffd"):      # 不完整的 UTF-8 字节，等下一个 token
                    text = text[:-1]
                if MODEL_KIND != "sft" and "\n\n" in text:   # 旧模型：新段落就停，避免跑题
                    shown = text.split("\n\n")[0]
                    self.events.put(("text", shown))
                    break
                if text and text != shown:
                    shown = text
                    self.events.put(("text", text))

            dt = time.time() - t0
            reply = self._tidy(shown)
            rate = n_tok / dt if dt > 0 else 0
            self.events.put(("done", (reply, n_tok, dt, rate)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.events.put(("error", f"生成失败: {e}"))

    @staticmethod
    def _tidy(text):
        """整理续写结果：去掉句首孤立标点，砍掉被长度上限截断的半句。"""
        text = text.strip().lstrip(".,;:!?—- ").strip()
        if text and text[-1] not in ".!?\"')”…":
            cut = max(text.rfind(c) for c in ".!?")
            if cut > 40:
                text = text[:cut + 1]
        return text or "(模型没有输出内容)"

    # ---------------- UI 更新（只在主线程执行） ----------------
    def _drain_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "text":
                    self.reply_label.configure(text=payload)
                    self._scroll_bottom()
                elif kind == "done":
                    reply, n_tok, dt, rate = payload
                    self.reply_label.configure(text=reply)
                    dtype_name = str(DTYPE).replace("torch.", "")
                    self.status.configure(
                        text=f"{DEVICE} · {dtype_name} · {n_tok} tokens / {dt:.1f}s ({rate:.1f} tok/s)")
                    self._finish()
                elif kind == "ready":
                    self.status.configure(text=payload)
                    self._finish()
                    self._add_bubble("assistant",
                                     "模型已就绪（355M，指令微调版）。用英文输入简单指令，例如：\n"
                                     "Give three tips for staying healthy.\n"
                                     "What is the capital of France?\n"
                                     "它只支持单轮英文问答，不具备中文、翻译和多轮对话能力。")
                elif kind == "error":
                    self.status.configure(text=payload)
                    if self.busy:
                        self.reply_label.configure(text=f"[错误] {payload}")
                    self._finish()
        except queue.Empty:
            pass
        self.after(40, self._drain_events)

    def _finish(self):
        self.busy = False
        self.send_btn.configure(state="normal", text="发送")
        self.input.focus_set()

    def _add_bubble(self, role, text):
        row = ctk.CTkFrame(self.chat, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=6)

        is_user = role == "user"
        bubble = ctk.CTkFrame(row, corner_radius=14,
                              fg_color="#2F6BFF" if is_user else "#242832")
        bubble.pack(side="right" if is_user else "left")

        label = ctk.CTkLabel(bubble, text=text, justify="left", anchor="w",
                             wraplength=self._wrap_width(),
                             font=(FONT, 14),
                             text_color="#FFFFFF" if is_user else "#E8EBF2")
        label.pack(padx=14, pady=9)
        self.bubbles.append(label)
        self._scroll_bottom()
        return label

    def _wrap_width(self):
        return max(280, int(self.chat.winfo_width() * 0.68))

    def _on_chat_resize(self, _event=None):
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._apply_wrap_width)

    def _apply_wrap_width(self):
        self._resize_job = None
        w = self._wrap_width()
        for label in self.bubbles:
            label.configure(wraplength=w)

    def _scroll_bottom(self):
        try:
            self.chat._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass


if __name__ == "__main__":
    app = ChatApp()
    app.mainloop()
