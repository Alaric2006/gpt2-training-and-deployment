"""Evaluate SFT checkpoints on val.bin with a common answer-only and full-text metric."""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import GPT, GPTConfig  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EOS_TOKEN = 50256
ENC = None
SEP_PATTERNS = None
LOOKBACK = 2048


def init_mask():
    global ENC, SEP_PATTERNS
    import tiktoken
    ENC = tiktoken.get_encoding("gpt2")
    SEP_PATTERNS = [ENC.encode(s) for s in ("\n\n### Response:\n", "### Response:\n")]


def answer_mask(seg):
    mask = [False] * len(seg)
    is_answer = False
    i, n = 0, len(seg)
    while i < n:
        if seg[i] == EOS_TOKEN:
            if is_answer:
                mask[i] = True
            is_answer = False
            i += 1
            continue
        hit = 0
        for pat in SEP_PATTERNS:
            if seg[i:i + len(pat)] == pat:
                hit = len(pat)
                break
        if hit:
            i += hit
            is_answer = True
            continue
        if is_answer:
            mask[i] = True
        i += 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/sft/val.bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    init_mask()
    torch.manual_seed(0)
    ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
    model_args = dict(ck["model_args"])
    block = model_args["block_size"]
    model = GPT(GPTConfig(**model_args))
    sd = ck["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.to(DEVICE).eval()

    data = np.fromfile(args.data, dtype=np.uint16, offset=1024).astype(np.int64)
    starts = list(range(0, len(data) - block - 1, block))
    ans_sum = ans_tok = full_sum = full_tok = 0.0
    t0 = __import__("time").time()

    with torch.inference_mode():
        for bi in range(0, len(starts), args.batch_size):
            xs, ya, yf = [], [], []
            for s in starts[bi:bi + args.batch_size]:
                lo = max(0, s - LOOKBACK)
                seg = data[lo:s + block + 1].tolist()
                keep = answer_mask(seg)[s - lo + 1:]
                x = data[s:s + block]
                y = data[s + 1:s + 1 + block].copy()
                keep_t = np.asarray(keep, dtype=bool)
                if not keep_t.any():
                    keep_t[-1] = True
                ya.append(np.where(keep_t, y, -1))
                yf.append(y)
                xs.append(x)
            x = torch.from_numpy(np.stack(xs)).to(DEVICE)
            ya = torch.from_numpy(np.stack(ya)).to(DEVICE)
            yf = torch.from_numpy(np.stack(yf)).to(DEVICE)
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, yf)
            else:
                logits, _ = model(x, yf)
            logits = logits.view(-1, logits.size(-1)).float()
            ans_sum += float(F.cross_entropy(logits, ya.view(-1), reduction="sum", ignore_index=-1).item())
            ans_tok += int((ya != -1).sum().item())
            full_sum += float(F.cross_entropy(logits, yf.view(-1), reduction="sum").item())
            full_tok += int(yf.numel())

    res = {
        "checkpoint": args.ckpt,
        "iter_num": ck.get("iter_num"),
        "loss_mask": ck.get("loss_mask"),
        "answer_loss": ans_sum / ans_tok,
        "answer_ppl": math.exp(ans_sum / ans_tok),
        "answer_tokens": int(ans_tok),
        "full_loss": full_sum / full_tok,
        "full_ppl": math.exp(full_sum / full_tok),
        "full_tokens": int(full_tok),
        "elapsed_sec": round(__import__("time").time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
