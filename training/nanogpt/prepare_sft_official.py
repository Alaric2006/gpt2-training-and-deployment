"""
prepare.py —— 把 tatsu-lab/alpaca 转成 nanoGPT 风格的 uint16 .bin（SFT 用）

用法（在仓库根目录）:
    python data/sft/prepare.py

输出（与本文件同目录）:
    data/sft/train.bin
    data/sft/val.bin

文件结构: 1024 字节头（256 个 int32）+ uint16 token 流。
每段文本格式:
    Below is an instruction that describes a task.

    ### Instruction:
    {instruction}

    ### Response:
    {output}
并在每条样本末尾追加 <|endoftext|>(50256) 作为文档分隔符（模型靠它切段）。
"""

import os
import random

import numpy as np
import tiktoken
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 1024          # 单条样本最大 token 数
EOS_TOKEN = 50256       # GPT-2 <|endoftext|>
HEADER_TOKENS = 256     # 256 * 4 字节 = 1024 字节头
VAL_RATIO = 0.02
SEED = 1337

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)

ENC = tiktoken.get_encoding("gpt2")


def build_text(rec):
    """input 非空时并入 Instruction 段（alpaca 官方推荐用法）"""
    instruction = (rec.get("instruction") or "").strip()
    extra_input = (rec.get("input") or "").strip()
    if extra_input:
        instruction = f"{instruction}\n\n### Input:\n{extra_input}"
    output = (rec.get("output") or "").strip()
    return PROMPT_TEMPLATE.format(instruction=instruction, output=output)


def encode_example(text):
    """tokenize + 补 EOS；超长截断尾部（分隔符在开头，不会被截掉）"""
    tokens = ENC.encode_ordinary(text)
    if len(tokens) > MAX_LEN - 1:
        tokens = tokens[: MAX_LEN - 1]
    return tokens + [EOS_TOKEN]


def write_bin(path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    header = np.zeros(HEADER_TOKENS, dtype=np.int32)
    header[0] = 20240520   # magic
    header[1] = 1          # version
    header[2] = len(arr)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(arr.tobytes())
    print(f"[write] {path}: {len(arr):,} tokens ({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    print("[load] HuggingFace tatsu-lab/alpaca ...")
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    records = list(ds)
    random.Random(SEED).shuffle(records)
    n_val = max(1, int(len(records) * VAL_RATIO))
    splits = {"val": records[:n_val], "train": records[n_val:]}

    print(f"[check] sep token ids = {ENC.encode(chr(10)*2 + '### Response:' + chr(10))}")

    for name, recs in splits.items():
        tokens, total_len = [], 0
        for r in recs:
            ids = encode_example(build_text(r))
            tokens.extend(ids)
            total_len += len(ids)
        write_bin(os.path.join(BASE_DIR, f"{name}.bin"), tokens)
        print(f"[stat] {name}: {len(recs):,} examples, avg {total_len/len(recs):.1f} tokens/example")

    sample = encode_example(build_text(splits["train"][0]))
    print("\n=== sample (decoded) ===")
    print(ENC.decode(sample))
    print("=== end sample ===")


if __name__ == "__main__":
    main()
