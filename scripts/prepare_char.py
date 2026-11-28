"""Prepare Tiny Shakespeare as a character-level dataset with 90/5/5 contiguous splits."""

import argparse
import hashlib
import json
import os
import pickle
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "shakespeare_char"))
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    raw_path = os.path.join(args.out_dir, "input.txt")
    if not os.path.exists(raw_path):
        print(f"downloading {args.url}")
        urllib.request.urlretrieve(args.url, raw_path)
    text = open(raw_path, encoding="utf-8").read()
    n = len(text)
    n_train = int(n * 0.90)
    n_val = int(n * 0.95)
    splits = {
        "train": text[:n_train],
        "val": text[n_train:n_val],
        "test": text[n_val:],
    }

    chars = sorted(set(splits["train"]))
    unseen = sorted(set(splits["val"] + splits["test"]) - set(chars))
    if unseen:
        chars = chars + ["<unk>"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    unk_id = stoi.get("<unk>")

    stats = {}
    for name, s in splits.items():
        if unseen:
            ids = [stoi.get(ch, unk_id) for ch in s]
        else:
            ids = [stoi[ch] for ch in s]
        arr = np.asarray(ids, dtype=np.uint16)
        path = os.path.join(args.out_dir, f"{name}.bin")
        arr.tofile(path)
        stats[name] = {
            "chars": len(s),
            "tokens": int(len(arr)),
            "sha256": sha256_bytes(arr.tobytes()),
        }

    meta = {"vocab_size": len(chars), "stoi": stoi, "itos": itos}
    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    report = {
        "source": args.url,
        "source_sha256": sha256_bytes(text.encode("utf-8")),
        "total_chars": n,
        "vocab_size": len(chars),
        "vocab": "".join(chars),
        "unseen_in_val_test": unseen,
        "splits": stats,
        "split_protocol": "contiguous 90% / 5% / 5%; no window crosses split boundaries",
    }
    with open(os.path.join(args.out_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
