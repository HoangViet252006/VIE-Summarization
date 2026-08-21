"""Fetch benchmark datasets and record provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"

VIT5_TABLE1 = {
    "vietnews": {"train": 99_134, "test": 22_498},
    "wikilingua": {"train": 13_707, "test": 3_916},
}

CARD_REFERENCE = {
    "xlsum": {"train": 32_111, "validation": 4_013, "test": 4_013},
}

SOURCES = {
    "vietnews": [
        ("hf", "nam194/vietnews", None),
        ("hf", "ithieund/VietNews-Abs-Sum", None),
    ],
    "wikilingua": [
        ("hf", "huy-nh-2000/wikilingua", "vietnamese"),
        ("hf", "Linhz/Wikilingua_VN", None),
        ("hf", "GEM/wiki_lingua", "vi"),
    ],
    "xlsum": [
        ("hf", "csebuetnlp/xlsum", "vietnamese"),
        ("hf_parquet", "csebuetnlp/xlsum", "vietnamese"),
    ],
}

PARQUET_REVISION = "refs/convert/parquet"

SOURCE_FIELDS = ["src_lang", "article", "text", "source", "document", "src", "content", "body"]
TARGET_FIELDS = ["tgt_lang", "abstract", "summary", "target", "tgt", "highlights", "headline"]

FORBIDDEN_FIELDS = {"src_en", "tgt_en"}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def detect_fields(column_names: list[str]) -> tuple[str | None, str | None]:
    """Pick the source/target columns by name, in SOURCE_FIELDS/TARGET_FIELDS order."""
    lowered = {c.lower(): c for c in column_names if c.lower() not in FORBIDDEN_FIELDS}
    src = next((lowered[c] for c in SOURCE_FIELDS if c in lowered), None)
    tgt = next((lowered[c] for c in TARGET_FIELDS if c in lowered), None)
    return src, tgt


def normalize_split_name(name: str) -> str:
    n = name.lower()
    if n.startswith("train"):
        return "train"
    if n.startswith(("val", "dev")):
        return "validation"
    if n.startswith("test"):
        return "test"
    return n


def load_parquet_branch(repo: str, config: str | None):
    """Load one config of a script-based dataset from the Hub's auto-converted parquet branch."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_url

    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=PARQUET_REVISION)
    prefix = f"{config}/" if config else ""
    data_files: dict[str, list[str]] = {}
    for name in sorted(files):
        if not name.startswith(prefix) or not name.endswith(".parquet"):
            continue
        split = normalize_split_name(name[len(prefix):].split("/")[0])
        data_files.setdefault(split, []).append(
            hf_hub_url(repo, name, repo_type="dataset", revision=PARQUET_REVISION)
        )
    if not data_files:
        raise FileNotFoundError(
            f"no parquet files under {prefix!r} on {repo}@{PARQUET_REVISION}"
        )
    return load_dataset("parquet", data_files=data_files)


def fetch(dataset: str, out_dir: Path) -> dict:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    for kind, repo, config in SOURCES[dataset]:
        try:
            if kind == "hf":
                print(f"[fetch] trying {repo}" + (f" (config={config})" if config else ""))
                ds = load_dataset(repo, config) if config else load_dataset(repo)
            elif kind == "hf_parquet":
                print(f"[fetch] trying {repo}@{PARQUET_REVISION}"
                      + (f" (config={config})" if config else ""))
                ds = load_parquet_branch(repo, config)
            else:
                continue
        except Exception as exc:
            msg = f"{repo}: {type(exc).__name__}: {str(exc)[:200]}"
            print(f"[fetch]   FAILED {msg}")
            errors.append(msg)
            continue

        record: dict = {
            "dataset": dataset,
            "source_repo": repo,
            "source_config": config,
            "source_kind": kind,
            "source_revision": PARQUET_REVISION if kind == "hf_parquet" else None,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "splits": {},
            "errors_before_success": errors,
        }

        for split_name in ds:
            split = ds[split_name]
            src_f, tgt_f = detect_fields(split.column_names)
            if src_f is None or tgt_f is None:
                raise SystemExit(
                    f"Could not identify source/target columns in {repo}:{split_name}. "
                    f"Columns are {split.column_names}. Add them to SOURCE_FIELDS/TARGET_FIELDS."
                )

            canon = normalize_split_name(split_name)
            path = out_dir / f"{canon}.jsonl"
            n_written = 0
            with path.open("w", encoding="utf-8") as fh:
                for i, row in enumerate(split):
                    source = (row[src_f] or "").strip()
                    target = (row[tgt_f] or "").strip()
                    if not source or not target:
                        continue
                    fh.write(
                        json.dumps(
                            {"id": f"{canon}-{i}", "source": source, "reference": target},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n_written += 1

            try:
                file_ref = str(path.relative_to(REPO_ROOT))
            except ValueError:
                file_ref = str(path)

            record["splits"][canon] = {
                "file": file_ref,
                "rows_raw": split.num_rows,
                "rows_written": n_written,
                "dropped_empty": split.num_rows - n_written,
                "source_field": src_f,
                "target_field": tgt_f,
                "columns": split.column_names,
                "sha256": sha256_of(path),
            }
            print(f"[fetch]   {canon}: {n_written} rows -> {path.name}")

        record["vit5_table1_check"] = compare_to_vit5(dataset, record["splits"])
        (out_dir / "provenance.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return record

    raise SystemExit(f"All sources failed for {dataset}:\n  " + "\n  ".join(errors))


def compare_to_vit5(dataset: str, splits: dict) -> dict:
    """Task 1.4 — the check that determines what Study 0 can claim."""
    ref = VIT5_TABLE1.get(dataset)
    ref_source = "ViT5 Table 1 (Phan et al., NAACL 2022 SRW)"
    if not ref:
        ref = CARD_REFERENCE.get(dataset)
        ref_source = "source dataset card"
    if not ref:
        return {"applicable": False, "reason": f"No split-size reference for {dataset}"}

    out: dict = {"applicable": True, "reference": ref, "reference_source": ref_source,
                 "ours": {}, "verdict": None}
    for split, expected in ref.items():
        ours = splits.get(split, {}).get("rows_written")
        out["ours"][split] = ours
        if ours is not None:
            out.setdefault("delta", {})[split] = ours - expected

    train_ours = splits.get("train", {}).get("rows_written")
    if train_ours is None:
        out["verdict"] = "INCONCLUSIVE — no train split found"
    elif ref_source == "source dataset card":
        rel = (train_ours - ref["train"]) / ref["train"]
        deltas = out.get("delta", {})
        if abs(rel) <= 0.02:
            out["verdict"] = (
                f"MATCHES the {SOURCES[dataset][0][1]} dataset card (within 2%): "
                f"{deltas}. The download is the split the card describes."
            )
        else:
            out["verdict"] = (
                f"DIFFERS from the {SOURCES[dataset][0][1]} dataset card by {rel:+.1%} "
                f"on train: {deltas}. Resolve before reporting any number on this "
                "benchmark — a mirror that is not the documented split cannot be "
                "compared to published results on it."
            )
    else:
        rel = (train_ours - ref["train"]) / ref["train"]
        if abs(rel) <= 0.02:
            out["verdict"] = (
                "MATCHES ViT5 Table 1 (within 2%) — this copy is plausibly already "
                "deduplicated by the ViT5/Tran et al. pipeline. Study 0 should compare "
                "against a rawer source if one can be obtained."
            )
        elif rel > 0.02:
            out["verdict"] = (
                f"LARGER than ViT5 Table 1 by {rel:.1%} — plausibly the raw VNDS release. "
                "This is the better starting point for Study 0: duplication should be "
                "measurable here."
            )
        else:
            out["verdict"] = (
                f"SMALLER than ViT5 Table 1 by {abs(rel):.1%} — this mirror applied "
                "filtering beyond ViT5's. Record what, if documented."
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(SOURCES))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="dataset root; defaults to ./data (Colab: a Drive path so the "
                         "download survives a session restart). Path only — the fetch, "
                         "normalization and provenance record are identical either way.")
    args = ap.parse_args()

    targets = sorted(SOURCES) if args.all else ([args.dataset] if args.dataset else [])
    if not targets:
        ap.error("pass --dataset NAME or --all")

    out_root = args.out_dir or DATA_DIR
    for name in targets:
        rec = fetch(name, out_root / name)
        print(f"\n[{name}] verdict: {rec['vit5_table1_check'].get('verdict')}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
