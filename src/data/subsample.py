"""Materialize a seeded random subsample of a split as a real split file."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def subsample(dataset: str, split: str, n: int, seed: int, data_dir: Path) -> Path:
    src_path = data_dir / dataset / f"{split}.jsonl"
    if not src_path.exists():
        raise SystemExit(f"{src_path} not found — fetch the split first")

    with src_path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    if n >= len(rows):
        raise SystemExit(f"--n {n} >= split size {len(rows)}; use the full split instead")

    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    out_path = data_dir / dataset / f"{split}_sample{n}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for i in idx:
            fh.write(json.dumps(rows[i], ensure_ascii=False) + "\n")

    record = {
        "derived_from": {
            "file": str(src_path),
            "rows": len(rows),
            "sha256": sha256_of(src_path),
        },
        "split_name": f"{split}_sample{n}",
        "n": n,
        "seed": seed,
        "sampler": "random.Random(seed).sample(range(N), n), indices sorted ascending",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256_of(out_path),
        "caveat": (
            "Subsample. Report its bootstrap CI, never a bare point estimate, and never "
            "compare it to a full-split number as though the difference were a model effect."
        ),
    }
    rec_path = data_dir / dataset / f"{split}_sample{n}.provenance.json"
    rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[subsample] {n} of {len(rows)} rows (seed={seed}) -> {out_path.name}")
    print(f"[subsample] provenance -> {rec_path.name}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=None)
    args = ap.parse_args()

    subsample(args.dataset, args.split, args.n, args.seed, args.data_dir or DATA_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
