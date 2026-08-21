"""Score a predictions file and append to the run registry."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.eval.bootstrap import bootstrap_ci, compare_systems
from src.eval.metrics import (
    ROUGE_TYPES,
    ROUGE_TYPES_ALL,
    compute_all_tokenizations,
    length_stats,
    novel_ngram_ratio,
    repeated_ngram_ratio,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"

RETIRED_PREDICTIONS = {
    "B@wikilingua": (
        "superseded by B@wikilingua_new on 11/08/2026 — a different model with 0.28 "
        "ROUGE-L more and no training provenance. Use predictions/B@wikilingua_new.jsonl."
    ),
}


def check_not_retired(path: Path | None, allow: bool = False) -> None:
    """Refuse a retired predictions file unless explicitly allowed."""
    if path is None:
        return
    reason = RETIRED_PREDICTIONS.get(Path(path).stem)
    if reason is None:
        return
    if allow:
        print(f"[warn] {Path(path).stem} is RETIRED ({reason}) — proceeding under "
              f"--allow-retired; do not put this number in a comparison table")
        return
    raise SystemExit(
        f"refusing to score retired predictions file '{path}':\n  {reason}\n"
        f"  Pass --allow-retired if you really mean to rescore it."
    )

RUNS_FIELDS = [
    "run_id", "system_id", "dataset", "split", "n_items", "seed",
    "rouge1_syl", "rouge2_syl", "rougeL_syl", "rougeLsum_syl",
    "rouge1_word", "rouge2_word", "rougeL_word", "rougeLsum_word",
    "rouge1_paper", "rouge2_paper", "rougeL_paper", "rougeLsum_paper",
    "rougeL_syl_ci_low", "rougeL_syl_ci_high",
    "bertscore_p", "bertscore_r", "bertscore_f1",
    "bertscore_f1_ci_low", "bertscore_f1_ci_high",
    "bertscore_model",
    "novel_2gram", "repeated_3gram", "gen_len_mean",
    "device", "torch_version", "transformers_version", "timestamp_utc", "notes",
]


def load_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_sources(dataset: str, split: str, data_dir: Path | None = None) -> dict[str, str]:
    """Join sources by id."""
    path = (data_dir or (REPO_ROOT / "data")) / dataset / f"{split}.jsonl"
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["id"]] = row["source"]
    return out


VIT5_TABLE2_VIETNEWS = {
    "BARTpho": (61.14, 30.31, 40.15),
    "ViT5base 256-length": (61.85, 31.70, 41.70),
    "ViT5base 1024-length": (62.77, 33.16, 42.75),
    "ViT5large 1024-length": (63.37, 34.24, 43.55),
}

VIT5_B0_ROW = "ViT5base 1024-length"


def _print_vit5_delta(paper_scores: dict[str, float], dataset: str) -> None:
    """Print the gap to Table 2 when we are scoring the paper's own Vietnews test file."""
    if dataset != "vietnews_vit5":
        return
    r1, r2, rl = (paper_scores[t] for t in ROUGE_TYPES)
    ref1, ref2, refl = VIT5_TABLE2_VIETNEWS[VIT5_B0_ROW]
    print(f"  vs ViT5 Table 2 [{VIT5_B0_ROW}]  "
          f"R-1 {r1:.2f} vs {ref1} ({r1 - ref1:+.2f})  "
          f"R-2 {r2:.2f} vs {ref2} ({r2 - ref2:+.2f})  "
          f"R-L {rl:.2f} vs {refl} ({rl - refl:+.2f})")


def env_info() -> dict[str, str]:
    info = {"device": "cpu", "torch_version": "n/a", "transformers_version": "n/a"}
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["device"] = f"cuda:{torch.cuda.get_device_name(0)}"
        elif torch.backends.mps.is_available():
            info["device"] = "mps"
    except Exception:
        pass
    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except Exception:
        pass
    info["device"] += f" ({platform.machine()})"
    return info


def migrate_runs_csv() -> None:
    """Rewrite the registry under the current header when columns have been added."""
    if not RUNS_CSV.exists():
        return
    with RUNS_CSV.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames == RUNS_FIELDS:
            return
        old_rows = list(reader)
        old_fields = reader.fieldnames or []

    dropped = [f for f in old_fields if f not in RUNS_FIELDS]
    if dropped:
        raise SystemExit(
            f"{RUNS_CSV.name} has columns not in RUNS_FIELDS: {dropped}. Refusing to migrate "
            "— that would delete recorded results. Reconcile RUNS_FIELDS by hand."
        )
    with RUNS_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RUNS_FIELDS)
        w.writeheader()
        for row in old_rows:
            w.writerow({k: row.get(k, "") for k in RUNS_FIELDS})
    added = [f for f in RUNS_FIELDS if f not in old_fields]
    print(f"[score] migrated {RUNS_CSV.name}: added columns {added}; "
          f"{len(old_rows)} existing rows left blank there")


_IDENTITY_FIELDS = (
    "system_id", "dataset", "split", "n_items",
    "rouge1_syl", "rouge2_syl", "rougeL_syl",
    "rouge1_word", "rouge2_word", "rougeL_word",
    "rouge1_paper", "rouge2_paper", "rougeL_paper",
)


def update_runs_csv(system_id: str, dataset: str, split: str, values: dict) -> int:
    """Fill given columns on existing registry rows in place. Returns rows touched."""
    migrate_runs_csv()
    if not RUNS_CSV.exists():
        return 0
    with RUNS_CSV.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    touched = 0
    for row in rows:
        if (row["system_id"], row["dataset"], row["split"]) == (system_id, dataset, split):
            row.update(values)
            touched += 1

    if touched:
        with RUNS_CSV.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=RUNS_FIELDS)
            w.writeheader()
            w.writerows({k: r.get(k, "") for k in RUNS_FIELDS} for r in rows)
    return touched


def append_run(row: dict) -> bool:
    """Append a result row, unless the identical measurement is already recorded."""
    RESULTS_DIR.mkdir(exist_ok=True)
    migrate_runs_csv()
    exists = RUNS_CSV.exists()

    if exists:
        key = tuple(str(row.get(f, "")) for f in _IDENTITY_FIELDS)
        with RUNS_CSV.open(newline="", encoding="utf-8") as fh:
            for old in csv.DictReader(fh):
                if tuple(str(old.get(f, "")) for f in _IDENTITY_FIELDS) == key:
                    print(f"[score] identical result already in {RUNS_CSV.name} "
                          f"as run_id={old['run_id']}; not duplicating")
                    return False

    with RUNS_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RUNS_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RUNS_FIELDS})
    return True


def score(path: Path, dataset: str, split: str, seed: int, notes: str,
          data_dir: Path | None = None, system_id: str | None = None,
          update: bool = False) -> dict:
    rows = load_predictions(path)
    if not rows:
        raise SystemExit(f"{path} is empty")

    preds = [r["generated"] for r in rows]
    refs = [r["reference"] for r in rows]
    source_map = load_sources(dataset, split, data_dir)
    srcs = [r.get("source") or source_map.get(r["id"], "") for r in rows]
    if not any(srcs):
        print("  WARN: no sources available; novel-n-gram will read 0.0 and is NOT meaningful")
    system_id = system_id or path.stem

    print(f"[score] {system_id}: {len(rows)} items from {path.name}")
    allt = compute_all_tokenizations(preds, refs)
    syl, word, paper = allt["syllable"], allt["word"], allt["paper"]

    _, ci_low, ci_high = bootstrap_ci(syl.per_example["rougeL"])
    novel = sum(novel_ngram_ratio(p, s, 2) for p, s in zip(preds, srcs)) / len(preds)
    repeated = sum(repeated_ngram_ratio(p, 3) for p in preds) / len(preds)
    lens = length_stats(preds)

    m_syl, m_word, m_paper = syl.means, word.means, paper.mid
    print("  ROUGE (paper)   : " + "  ".join(f"{t}={m_paper[t]:.2f}" for t in ROUGE_TYPES_ALL)
          + "   <- ViT5-COMPARABLE (use these against Table 2)")
    print("  ROUGE (syllable): " + "  ".join(f"{t}={m_syl[t]:.2f}" for t in ROUGE_TYPES_ALL)
          + "   <- quality/diagnostic; NOT comparable to any published number")
    print("  ROUGE (word-seg): " + "  ".join(f"{t}={m_word[t]:.2f}" for t in ROUGE_TYPES_ALL))
    print(f"  rougeL syllable 95% CI: [{ci_low:.2f}, {ci_high:.2f}]")
    print(f"  novel 2-gram={novel:.3f}  repeated 3-gram={repeated:.3f}  gen_len={lens['mean']:.1f}")
    _print_vit5_delta(m_paper, dataset)

    env = env_info()
    row = {
        "run_id": f"{system_id}-{split}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
        "system_id": system_id,
        "dataset": dataset,
        "split": split,
        "n_items": len(rows),
        "seed": seed,
        "rouge1_syl": round(m_syl["rouge1"], 4),
        "rouge2_syl": round(m_syl["rouge2"], 4),
        "rougeL_syl": round(m_syl["rougeL"], 4),
        "rougeLsum_syl": round(m_syl["rougeLsum"], 4),
        "rouge1_word": round(m_word["rouge1"], 4),
        "rouge2_word": round(m_word["rouge2"], 4),
        "rougeL_word": round(m_word["rougeL"], 4),
        "rougeLsum_word": round(m_word["rougeLsum"], 4),
        "rouge1_paper": round(m_paper["rouge1"], 4),
        "rouge2_paper": round(m_paper["rouge2"], 4),
        "rougeL_paper": round(m_paper["rougeL"], 4),
        "rougeLsum_paper": round(m_paper["rougeLsum"], 4),
        "rougeL_syl_ci_low": round(ci_low, 4),
        "rougeL_syl_ci_high": round(ci_high, 4),
        "novel_2gram": round(novel, 4),
        "repeated_3gram": round(repeated, 4),
        "gen_len_mean": round(lens["mean"], 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
        **env,
    }
    if update:
        metric_cols = {k: v for k, v in row.items()
                       if k not in ("run_id", "timestamp_utc", "notes", "device",
                                    "torch_version", "transformers_version")}
        if not any(srcs):
            metric_cols.pop("novel_2gram", None)
            print("  (sources unavailable: leaving the stored novel_2gram untouched)")
        n = update_runs_csv(system_id, dataset, split, metric_cols)
        print(f"[score] updated {n} row(s) in {RUNS_CSV.name}" if n else
              f"[score] WARN: no row matches {system_id}/{dataset}/{split} — "
              "drop --update to append a new one")
    elif append_run(row):
        print(f"[score] appended to {RUNS_CSV.name}")
    return {"per_example": syl.per_example, "row": row}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--compare", type=Path, help="baseline predictions for a paired bootstrap")
    ap.add_argument("--dataset", default="vietnews")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--notes", default="")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="dataset root for source lookup; defaults to ./data "
                         "(Colab: a Drive path). Path only — metrics are unaffected.")
    ap.add_argument("--system-id", default=None,
                    help="registry system_id; defaults to the predictions filename stem")
    ap.add_argument("--update", action="store_true",
                    help="refresh the metric columns of this run's EXISTING registry row "
                         "instead of appending. Use when a metric was added after the run "
                         "was scored (e.g. ROUGE-Lsum); keeps run_id and timestamp intact.")
    args = ap.parse_args()

    result = score(args.predictions, args.dataset, args.split, args.seed, args.notes,
                   args.data_dir, args.system_id, args.update)

    if args.compare:
        base = score(args.compare, args.dataset, args.split, args.seed,
                     "(comparison baseline)", args.data_dir)
        ids_a = [r["id"] for r in load_predictions(args.compare)]
        ids_b = [r["id"] for r in load_predictions(args.predictions)]
        if ids_a != ids_b:
            overlap = len(set(ids_a) & set(ids_b))
            raise SystemExit(
                f"cannot pair {args.compare.name} with {args.predictions.name}: id sequences "
                f"differ ({len(ids_a)} vs {len(ids_b)} rows, {overlap} ids in common). The "
                "paired bootstrap compares position i against position i, so this would "
                "silently compare unrelated examples. Regenerate both on the same split."
            )
        print(f"\n=== paired bootstrap: {args.compare.stem} (A) vs {args.predictions.stem} (B) ===")
        for _, bs in compare_systems(base["per_example"], result["per_example"]).items():
            print("  " + bs.format_row())
    return 0


if __name__ == "__main__":
    sys.exit(main())
