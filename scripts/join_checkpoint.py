import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Join and SHA-256-check a checkpoint's release parts")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    record = records[args.checkpoint]
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".incomplete")
    digest = hashlib.sha256()
    with temporary.open("xb") as output:
        for part in record["parts"]:
            path = args.manifest.parent / part["file"]
            with path.open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    digest.update(block)
                    output.write(block)
    if digest.hexdigest() != record["sha256"]:
        raise SystemExit(f"SHA-256 mismatch. Incomplete output retained at {temporary}")
    temporary.rename(args.output)
    print(f"Verified {args.output}")


if __name__ == "__main__":
    main()
