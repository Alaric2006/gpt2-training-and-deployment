"""Generate several fixed character-level samples for the report."""

import argparse
import json
import os
import pickle
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import GPT, GPTConfig  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=os.path.join(PKG, "data", "shakespeare_char"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=200)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
    model_args = dict(ck["model_args"])
    model = GPT(GPTConfig(**model_args))
    sd = ck["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.to(DEVICE).eval()

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    prompts = ["ROMEO:", "KING HENRY VI:", "To be, or not to be"]
    seeds = [1337, 2026]
    result = {
        "checkpoint": args.ckpt,
        "iter_num": ck.get("iter_num"),
        "params": sum(p.numel() for p in model.parameters()),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "samples": [],
    }
    for prompt in prompts:
        for seed in seeds:
            torch.manual_seed(seed)
            ids = [stoi.get(ch, stoi.get("<unk>", 0)) for ch in prompt]
            idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)[None, ...]
            with torch.inference_mode():
                out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
            text = "".join(itos[int(i)] for i in out[0].tolist())
            result["samples"].append({"prompt": prompt, "seed": seed, "text": text})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
