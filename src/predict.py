"""Generate summaries from an already-trained checkpoint. NO TRAINING HAPPENS HERE."""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PRED_DIR = REPO_ROOT / "predictions"

EQUALIZED_DECODING = {
    "num_beams": 4,
    "no_repeat_ngram_size": 0,
    "length_penalty": 1.0,
    "min_new_tokens": 0,
    "max_new_tokens": 256,
    "early_stopping": True,
}


def pick_device(override: str | None = None) -> str:
    """Resolve the compute device."""
    import torch

    if override:
        return override
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def read_partial(path: Path) -> dict[str, dict]:
    """Load already-generated rows, tolerating a truncated last line from a killed process."""
    if not path.exists():
        return {}
    done: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[row["id"]] = row
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", default=None, help="override the config's test_split")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N items only — for calibration passes, never for a headline number")
    ap.add_argument("--tag", default=None, help="output basename; defaults to system_id")
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--decoding-preset", choices=["config", "equalized"], default="config",
                    help="'config' = the paper-matched values in the YAML; "
                         "'equalized' = our cross-system decoding control (README §14.0)")
    ap.add_argument("--model", default=None,
                    help="override model.name_or_path — used for the pretrained-LM probe")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--pred-dir", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore any existing .partial file")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the config's `seed:`. Beam/greedy decoding here is "
                         "already deterministic given fixed weights and inputs, so this "
                         "seed does not change the generated text — it exists so the config "
                         "snapshot in results/runs/ always matches the value that was "
                         "actually in effect, for parity with src/train.py.")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    system_id = cfg["system_id"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    dcfg, mcfg = cfg["data"], cfg["model"]
    gcfg = dict(cfg["decoding"])
    if args.decoding_preset == "equalized":
        gcfg = dict(EQUALIZED_DECODING)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from src.data.input_construction import format_source, preprocessing_from_config
    from src.utils.runlog import RunArtifacts, make_run_id, set_determinism

    cfg["seed"] = seed
    determinism = set_determinism(seed)
    device = pick_device(args.device)
    model_name = args.model or mcfg["name_or_path"]
    tag = args.tag or system_id
    ds_name = dcfg["dataset"]
    split = args.split or dcfg.get("test_split", "test")

    run_id = make_run_id(tag)
    run = RunArtifacts.create(run_id, root=args.run_root)
    run.save_config(cfg, source_path=args.config)
    run.save_env(device, determinism)

    data_dir = args.data_dir or DATA_DIR
    pred_dir = args.pred_dir or PRED_DIR
    pred_dir.mkdir(parents=True, exist_ok=True)

    default_split = dcfg.get("test_split", "test")
    basename = tag if split == default_split else f"{tag}.{split}"
    out_path = pred_dir / f"{basename}.jsonl"
    partial_path = pred_dir / f"{basename}.partial.jsonl"

    print(f"=== predict {tag} (inference only — no training) ===")
    print(f"  run_id={run_id}")
    print(f"  model={model_name}")
    print(f"  data={ds_name}/{split}  device={device}  decoding={args.decoding_preset}")

    rows = load_jsonl(data_dir / ds_name / f"{split}.jsonl", args.limit)
    if not rows:
        raise SystemExit(f"no rows in {data_dir / ds_name / f'{split}.jsonl'}")

    if args.fresh and partial_path.exists():
        partial_path.unlink()
    done = read_partial(partial_path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"  {len(rows)} items; {len(done)} already done, {len(todo)} to generate")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, attn_implementation="sdpa")
    except (ValueError, TypeError):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    coverage_cfg = mcfg.get("coverage")
    segments_cfg = mcfg.get("segments")
    if coverage_cfg or segments_cfg:
        marker = "coverage_gate" if coverage_cfg else "segment_grounding"
        if coverage_cfg:
            from src.models.coverage_attention import apply_coverage_attention

            info = apply_coverage_attention(model, coverage_cfg)
            label = (f"coverage attention: layers={info['n_layers_patched']} "
                     f"gate_params={info['gate_params']:,} ({info['gate_params_pct']}%)")
        if segments_cfg:
            from src.models.segment_grounding import apply_segment_grounding

            info = apply_segment_grounding(model, segments_cfg, tokenizer)
            label = (f"segment grounding: layers={info['n_layers_patched']} "
                     f"mode={info['mode']} new_params={info['new_params']:,} "
                     f"({info['new_params_pct']}%)")

        ckpt_path = Path(model_name)
        if ckpt_path.exists():
            weights_file = ckpt_path / "model.safetensors"
            if weights_file.exists():
                from safetensors.torch import load_file as load_safetensors

                raw_state_dict = load_safetensors(str(weights_file))
            else:
                import torch

                raw_state_dict = torch.load(ckpt_path / "pytorch_model.bin", map_location="cpu")
            missing, _ = model.load_state_dict(raw_state_dict, strict=False)
            arch_keys = [k for k in missing if marker in k]
            if arch_keys:
                raise SystemExit(
                    f"{model_name} has no {marker} weights ({len(arch_keys)} missing) but the "
                    "config requests that architecture. Either this checkpoint was trained "
                    "without it, or it was saved by a different architecture revision."
                )
        print(f"  {label}")

    model.eval()
    model.to(device)

    gen_autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )

    pre = preprocessing_from_config(cfg)
    prefix, append_eos = pre["task_prefix"], pre["append_eos"]
    mode = dcfg.get("input_construction", "head_truncation")
    max_src = int(mcfg["max_source_length"])
    lead_sentences = int(dcfg.get("lead_sentences", 3))

    gen_kwargs = {
        "num_beams": int(gcfg.get("num_beams", 4)),
        "length_penalty": float(gcfg.get("length_penalty", 1.0)),
        "max_new_tokens": int(gcfg.get("max_new_tokens", 256)),
        "early_stopping": bool(gcfg.get("early_stopping", False)),
    }
    if int(gcfg.get("no_repeat_ngram_size", 0)):
        gen_kwargs["no_repeat_ngram_size"] = int(gcfg["no_repeat_ngram_size"])
    if int(gcfg.get("min_new_tokens", 0)):
        gen_kwargs["min_new_tokens"] = int(gcfg["min_new_tokens"])
    print(f"  generate({', '.join(f'{k}={v}' for k, v in gen_kwargs.items())})")

    texts = [format_source(r["source"], mode=mode, tokenizer=tokenizer, max_source_length=max_src,
                           lead_sentences=lead_sentences, **pre) for r in todo]
    order = sorted(range(len(todo)), key=lambda i: -len(texts[i]))

    t0 = time.time()
    n_new = 0
    bs = args.batch_size
    with partial_path.open("a", encoding="utf-8") as fout:
        for start in range(0, len(order), bs):
            idxs = order[start : start + bs]
            enc = tokenizer([texts[i] for i in idxs], max_length=max_src, truncation=True,
                            padding=True, return_tensors="pt").to(device)
            with torch.no_grad(), gen_autocast:
                out = model.generate(**enc, **gen_kwargs)
            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            for i, text in zip(idxs, decoded):
                row = todo[i]
                rec = {"id": row["id"], "reference": row["reference"], "generated": text.strip()}
                done[row["id"]] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_new += len(idxs)

            elapsed = time.time() - t0
            rate = n_new / elapsed if elapsed else 0.0
            remaining = (len(order) - n_new) / rate if rate else float("inf")
            print(f"  [{n_new}/{len(order)}] {rate:.2f} items/s  "
                  f"eta {remaining / 60:.1f} min", flush=True)

    gen_secs = time.time() - t0

    missing = [r["id"] for r in rows if r["id"] not in done]
    if missing:
        raise SystemExit(f"{len(missing)} items still ungenerated (e.g. {missing[:3]}); "
                         f"partial results kept in {partial_path}")

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(done[r["id"]], ensure_ascii=False) + "\n")
    partial_path.unlink(missing_ok=True)

    run.save_summary({
        "run_id": run_id,
        "system_id": system_id,
        "tag": tag,
        "mode": "inference_only",
        "trained_by_us": False,
        "model": model_name,
        "model_source": "released checkpoint — loaded and evaluated, never updated",
        "device": device,
        "seed": seed,
        "config_source": str(args.config),
        "dataset": ds_name,
        "split": split,
        "n_items": len(rows),
        "n_generated_this_run": n_new,
        "limit": args.limit,
        "decoding_preset": args.decoding_preset,
        "decoding": gen_kwargs,
        "task_prefix": prefix,
        "append_eos": append_eos,
        "input_construction": mode,
        "max_source_length": max_src,
        "batch_size": bs,
        "generate_runtime_sec": round(gen_secs, 1),
        "items_per_sec": round(n_new / gen_secs, 3) if gen_secs else None,
        "predictions_path": str(out_path),
    })

    print(f"  wrote {out_path} ({len(rows)} rows) in {gen_secs / 60:.1f} min")
    print(f"  run artifacts: {run.dir}")
    print(f"\nnext: python -m src.eval.score --predictions {out_path} "
          f"--dataset {ds_name} --split {split} --notes 'run_id={run_id}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
