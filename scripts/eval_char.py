"""Evaluate a character-level nanoGPT checkpoint on train/val/test bins."""

import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import GPT, GPTConfig  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate_split(model, path, block, batch_size):
    data = np.fromfile(path, dtype=np.uint16).astype(np.int64)
    starts = list(range(0, len(data) - block - 1, block))
    total_sum = 0.0
    total_tok = 0
    with torch.inference_mode():
        for i in range(0, len(starts), batch_size):
            xs, ys = [], []
            for s in starts[i:i + batch_size]:
                x = data[s:s + block]
                y = data[s + 1:s + 1 + block]
                xs.append(x)
                ys.append(y)
            x = torch.from_numpy(np.stack(xs)).to(DEVICE)
            y = torch.from_numpy(np.stack(ys)).to(DEVICE)
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, y)
            else:
                logits, _ = model(x, y)
            logits = logits.view(-1, logits.size(-1)).float()
            total_sum += float(F.cross_entropy(logits, y.view(-1), reduction="sum").item())
            total_tok += y.numel()
    loss = total_sum / total_tok
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": int(total_tok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=os.path.join(PKG, "data", "shakespeare_char"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
    model_args = dict(ck["model_args"])
    model = GPT(GPTConfig(**model_args))
    sd = ck["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.to(DEVICE).eval()
    block = model_args["block_size"]
    n_param = sum(p.numel() for p in model.parameters())

    metrics = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(args.data_dir, f"{split}.bin")
        metrics[split] = evaluate_split(model, path, block, args.batch_size)

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    ids = [stoi.get(ch, stoi.get("<unk>", 0)) for ch in args.prompt]
    idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)[None, ...]
    with torch.inference_mode():
        out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    sample = "".join(itos[int(i)] for i in out[0].tolist())

    result = {
        "checkpoint": args.ckpt,
        "iter_num": ck.get("iter_num"),
        "best_val_loss": float(ck["best_val_loss"]) if "best_val_loss" in ck else None,
        "model_args": model_args,
        "parameters": n_param,
        "metrics": metrics,
        "evaluation_protocol": (
            "每个分区单独处理：按 block_size 不重叠切窗（stride=block_size），"
            "窗口末尾不足 block_size+1 的尾段丢弃；loss 为按有效目标 token 加权的交叉熵总和/总 token 数"
        ),
        "generation": {
            "prompt": args.prompt,
            "seed": args.seed,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
            "sample": sample,
        },
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "torch": torch.__version__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
