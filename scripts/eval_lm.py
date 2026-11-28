"""Evaluate a nanoGPT checkpoint on a held-out token bin: token-averaged CE and perplexity."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GPT, GPTConfig  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
    model_args = dict(ck["model_args"])
    config = GPTConfig(**model_args)
    block = args.block_size or config.block_size

    model = GPT(config)
    sd = ck["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("WARN missing", missing[:5], "unexpected", unexpected[:5])
    n_param = sum(p.numel() for p in model.parameters())
    model.to(DEVICE).eval()

    data = np.memmap(args.data, dtype=np.uint16, mode="r", offset=1024)
    n = len(data)
    stride = block
    starts = list(range(0, n - block - 1, stride * args.batch_size))
    if args.max_batches:
        starts = starts[: args.max_batches]

    loss_sum = 0.0
    tokens = 0
    t0 = time.time()
    with torch.inference_mode():
        for bi, s in enumerate(starts):
            xs, ys = [], []
            for j in range(args.batch_size):
                p = s + j * stride
                if p + block + 1 > n:
                    break
                chunk = data[p : p + block + 1].astype(np.int64)
                xs.append(torch.from_numpy(chunk[:-1]))
                ys.append(torch.from_numpy(chunk[1:]))
            if not xs:
                continue
            x = torch.stack(xs).to(DEVICE, non_blocking=True)
            y = torch.stack(ys).to(DEVICE, non_blocking=True)
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            loss_sum += float(loss.item()) * y.numel()
            tokens += y.numel()
            if (bi + 1) % 50 == 0:
                print(f"[batch {bi+1}/{len(starts)}] tokens={tokens} avg_loss={loss_sum/tokens:.4f}", flush=True)

    elapsed = time.time() - t0
    avg_loss = loss_sum / tokens
    result = {
        "checkpoint": args.ckpt,
        "iter_num": ck.get("iter_num"),
        "best_val_loss": float(ck["best_val_loss"]) if "best_val_loss" in ck else None,
        "model_args": model_args,
        "parameters": n_param,
        "data": args.data,
        "data_tokens": int(n),
        "block_size": block,
        "batch_size": args.batch_size,
        "evaluated_tokens": int(tokens),
        "loss": avg_loss,
        "perplexity": math.exp(avg_loss),
        "elapsed_sec": round(elapsed, 1),
        "tokens_per_sec": round(tokens / elapsed, 1),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
