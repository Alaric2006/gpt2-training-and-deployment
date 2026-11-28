"""Build a fixed held-out test bin from an unused FineWebEdu parquet shard."""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken

EOT = 50256
HEADER_TOKENS = 256


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=5_000_000)
    args = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    pf = pq.ParquetFile(args.src)
    tokens = []
    docs = 0
    t0 = time.time()

    for rg in range(pf.metadata.num_row_groups):
        texts = pf.read_row_group(rg).column("text").to_pylist()
        for text in texts:
            tokens.extend(enc.encode(text, allowed_special={"<|endoftext|>"}))
            tokens.append(EOT)
            docs += 1
            if len(tokens) >= args.max_tokens:
                break
        if len(tokens) >= args.max_tokens:
            break

    arr = np.asarray(tokens[: args.max_tokens], dtype=np.uint16)
    header = np.zeros(HEADER_TOKENS, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = len(arr)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(header.tobytes())
        f.write(arr.tobytes())

    meta = {
        "source_parquet": args.src,
        "source_sha256": sha256(args.src),
        "output_bin": args.out,
        "output_sha256": sha256(args.out),
        "documents": docs,
        "tokens": int(len(arr)),
        "max_tokens": args.max_tokens,
        "tokenizer": "tiktoken gpt2",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "Unused FineWebEdu shard; did not participate in training or model selection.",
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
