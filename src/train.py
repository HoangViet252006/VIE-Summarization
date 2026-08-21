"""Fine-tune a seq2seq summarizer from a YAML config."""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PRED_DIR = REPO_ROOT / "predictions"
CKPT_DIR = REPO_ROOT / "checkpoints"

SMOKE_TRAIN, SMOKE_EVAL, SMOKE_EPOCHS = 100, 20, 1

SMOKE_BATCH = 2
SMOKE_WORKERS = 0

DEV_EVAL_N = 500


@contextmanager
def trusted_checkpoint_resume():
    """Work around transformers==4.46.3 + PyTorch>=2.6 on `Trainer.train(resume_from_checkpoint=...)`."""
    import torch

    original_load = torch.load

    def patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = patched_load
    try:
        yield
    finally:
        torch.load = original_load


def pick_device(override: str | None = None) -> str:
    """Resolve the compute device."""
    import torch

    if override:
        return override
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_precision(device: str, requested: str | None, cfg: dict) -> tuple[bool, bool, str]:
    """Choose (fp16, bf16) and explain why. NEVER silently picks fp16 for T5."""
    import torch

    if device != "cuda":
        return False, False, "cpu/mps: fp32 (fp16 and bf16 are CUDA-only here)"

    choice = requested or cfg.get("precision") or "auto"
    bf16_ok = torch.cuda.is_bf16_supported()

    if choice == "auto":
        if bf16_ok:
            return False, True, "bf16 (GPU supports it; safest and fastest for T5)"
        return True, False, ("fp16 + NaN guard (GPU has no bf16; T5 in fp16 can diverge — "
                             "the run aborts immediately if the loss goes non-finite)")
    if choice == "bf16":
        if not bf16_ok:
            raise SystemExit("precision: bf16 requested but this GPU does not support it")
        return False, True, "bf16 (requested)"
    if choice == "fp16":
        return True, False, "fp16 (requested) + NaN guard"
    if choice == "fp32":
        return False, False, "fp32 (requested; ~2x slower, always numerically safe)"
    raise SystemExit(f"unknown precision: {choice}")


def make_nan_guard():
    """Abort the moment the loss stops being finite, instead of finishing a ruined run."""
    import math

    from transformers import TrainerCallback

    class NanGuard(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = (logs or {}).get("loss")
            if loss is not None and not math.isfinite(loss):
                raise RuntimeError(
                    f"loss became non-finite ({loss}) at step {state.global_step}. This is the "
                    "classic T5-in-fp16 overflow. Re-run with --precision fp32, or on a "
                    "bf16-capable GPU (A100/L4). Do NOT use the resulting checkpoint."
                )

    return NanGuard()


def unlikelihood_repetition_loss(logits, labels, window: int = 0):
    """Token-level unlikelihood penalty on repeated n-grams (X2)."""
    import torch
    import torch.nn.functional as F

    B, T, V = logits.shape
    probs = F.softmax(logits, dim=-1)
    pad_mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~pad_mask, 0)

    step_losses = []
    for t in range(1, T):
        lo = 0 if not window else max(0, t - window)
        ctx_ids = safe_labels[:, lo:t]
        ctx_valid = pad_mask[:, lo:t]
        cur_valid = pad_mask[:, t]
        if not bool(cur_valid.any()):
            continue
        cur_id = safe_labels[:, t]

        ctx_ids_ext = ctx_ids.masked_fill(~ctx_valid, V)
        neg_mask_ext = torch.zeros(B, V + 1, device=logits.device, dtype=torch.bool)
        neg_mask_ext.scatter_(1, ctx_ids_ext, True)
        neg_mask = neg_mask_ext[:, :V]
        neg_mask.scatter_(1, cur_id.unsqueeze(1), False)

        p_t = probs[:, t, :]
        neg_term = -torch.log((1.0 - p_t).clamp_min(1e-6))
        step_loss = (neg_term * neg_mask.float()).sum(dim=1) * cur_valid.float()
        step_losses.append(step_loss)

    if not step_losses:
        return logits.new_zeros(())
    stacked = torch.stack(step_losses, dim=0)
    denom = pad_mask[:, 1:].float().sum().clamp_min(1.0)
    return stacked.sum() / denom


def make_repetition_penalty_trainer_cls(base_cls):
    """Wrap a Trainer class so `compute_loss` adds the X2 penalty."""

    class RepetitionPenaltyTrainer(base_cls):
        def __init__(self, *args, repetition_penalty_lambda: float = 0.0,
                    repetition_penalty_window: int = 0, **kwargs):
            super().__init__(*args, **kwargs)
            self.repetition_penalty_lambda = repetition_penalty_lambda
            self.repetition_penalty_window = repetition_penalty_window

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            outputs = model(**inputs)
            loss = outputs.loss
            if self.repetition_penalty_lambda > 0:
                ul = unlikelihood_repetition_loss(
                    outputs.logits, inputs["labels"], window=self.repetition_penalty_window
                )
                loss = loss + self.repetition_penalty_lambda * ul
            return (loss, outputs) if return_outputs else loss

    return RepetitionPenaltyTrainer


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true", help="100 train / 20 eval / 1 epoch")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None,
                    help="override device; use cpu for local smoke tests (T5 on MPS stalls)")
    ap.add_argument("--gen-limit", type=int, default=None,
                    help="cap generation items (smoke default 20)")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None,
                    help="auto (default) = bf16 if the GPU has it, else fp16 + NaN guard. "
                         "Use fp32 if an fp16 run diverges.")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="optimizer-step budget; overrides num_train_epochs. The practical "
                         "way to fit a run inside a Colab session.")
    ap.add_argument("--repetition-penalty-lambda", type=float, default=None,
                    help="X2 (docs/INTERVENTIONS.md §14.3): overrides "
                         "training.repetition_penalty_lambda. Pass 0 to run the mandatory "
                         "negative control -- recovers the exact plain-Trainer code path, "
                         "not just a zeroed loss term -- without editing the YAML.")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="dataset root; defaults to ./data (Colab: a Drive path)")
    ap.add_argument("--pred-dir", type=Path, default=None,
                    help="prediction output root; defaults to ./predictions")
    ap.add_argument("--run-root", type=Path, default=None,
                    help="run-artifact root; defaults to ./results/runs (Colab: a Drive path)")
    ap.add_argument("--resume", type=str, default=None,
                    help="checkpoint dir to resume from, or 'auto' to pick the latest in --output")
    ap.add_argument("--hub-repo", type=str, default=None,
                    help="Hugging Face repo id (user/name) to mirror every epoch's checkpoint "
                         "to, so a killed Kaggle/Colab session can be resumed. Needs a write "
                         "token in HF_TOKEN (or Kaggle Secrets > HF_TOKEN). "
                         "See src/utils/hub_sync.py.")
    ap.add_argument("--hub-public", action="store_true",
                    help="create --hub-repo public; default is private")
    ap.add_argument("--hub-weights-only", action="store_true",
                    help="mirror weights but not optimizer/scheduler/RNG state (~3x smaller, "
                         "~3x faster per epoch). A run resumed from such a checkpoint restarts "
                         "the optimizer, so only use it if upload time is the binding constraint.")
    ap.add_argument("--hub-pull", action="store_true",
                    help="before training, download the mirrored checkpoint from --hub-repo into "
                         "--output. Use with `--resume auto` to continue a killed session in a "
                         "fresh one. No-op if --output already holds a checkpoint.")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the config's `seed:`; lets you rerun the exact same recipe "
                         "reproducibly, or run a second seed for a variance check, without "
                         "editing the YAML. The value actually used is always recorded in "
                         "results/runs/<run_id>/{env.json,summary.json}.")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    system_id = cfg["system_id"]
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    dcfg, mcfg, tcfg, gcfg = cfg["data"], cfg["model"], cfg["training"], cfg["decoding"]

    data_dir = args.data_dir or DATA_DIR
    pred_dir = args.pred_dir or PRED_DIR

    import numpy as np
    import torch
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )
    from datasets import Dataset

    from src.data.input_construction import format_source, preprocessing_from_config
    from src.utils.runlog import RunArtifacts, make_run_id, set_determinism, split_log_history

    cfg["seed"] = seed
    determinism = set_determinism(seed)
    device = pick_device(args.device)
    tag = f"{system_id}{'-smoke' if args.smoke else ''}"

    run_id = make_run_id(system_id, smoke=args.smoke)
    run = RunArtifacts.create(run_id, root=args.run_root)
    run.save_config(cfg, source_path=args.config)
    run.save_env(device, determinism)

    out_dir = args.output or (CKPT_DIR / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== train {system_id}{' [SMOKE]' if args.smoke else ''} ===")
    print(f"  run_id={run_id}")
    print(f"  device={device}  seed={seed}  model={mcfg['name_or_path']}")
    print(f"  artifacts={run}")

    hub_sync = None
    if args.hub_repo and not args.smoke:
        from src.utils.hub_sync import HubCheckpointSync, pull_latest_checkpoint

        hub_sync = HubCheckpointSync(
            repo_id=args.hub_repo, out_dir=out_dir, private=not args.hub_public,
            weights_only=args.hub_weights_only, run_id=run_id,
        )
        if args.hub_pull:
            pull_latest_checkpoint(args.hub_repo, out_dir)
    elif args.hub_repo and args.smoke:
        print("  hub sync: disabled for --smoke (save_strategy is 'no', nothing to mirror)")

    ds_name = dcfg["dataset"]
    n_train = SMOKE_TRAIN if args.smoke else dcfg.get("train_subsample")
    n_eval = SMOKE_EVAL if args.smoke else DEV_EVAL_N

    train_rows = load_jsonl(data_dir / ds_name / f"{dcfg['train_split']}.jsonl", n_train)
    eval_rows = load_jsonl(data_dir / ds_name / f"{dcfg['eval_split']}.jsonl", n_eval)
    print(f"  train={len(train_rows)}  eval={len(eval_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(mcfg["name_or_path"], use_fast=True)
    load_kwargs = {}
    if mcfg.get("dropout_rate") is not None:
        load_kwargs["dropout_rate"] = float(mcfg["dropout_rate"])
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            mcfg["name_or_path"], attn_implementation="sdpa", **load_kwargs
        )
    except (ValueError, TypeError):
        model = AutoModelForSeq2SeqLM.from_pretrained(mcfg["name_or_path"], **load_kwargs)

    coverage_cfg = mcfg.get("coverage")
    if coverage_cfg:
        from src.models.coverage_attention import apply_coverage_attention

        coverage_info = apply_coverage_attention(model, coverage_cfg)
        print(f"  coverage attention: layers={coverage_info['n_layers_patched']}"
              f"/{len(model.decoder.block)} ({coverage_cfg.get('layers', 'all')}) "
              f"init_gate={coverage_info['init_gate']} "
              f"gate_params={coverage_info['gate_params']:,} "
              f"({coverage_info['gate_params_pct']}%)")
    else:
        coverage_info = None

    segments_cfg = mcfg.get("segments")
    if segments_cfg:
        from src.models.segment_grounding import apply_segment_grounding

        segments_info = apply_segment_grounding(model, segments_cfg, tokenizer)
        print(f"  segment grounding: layers={segments_info['n_layers_patched']}"
              f"/{len(model.decoder.block)} mode={segments_info['mode']} "
              f"d_seg={segments_info['d_seg']} max_segments={segments_info['max_segments']} "
              f"boundary_tokens={segments_info['n_boundary_tokens']} "
              f"new_params={segments_info['new_params']:,} "
              f"({segments_info['new_params_pct']}%)")
    else:
        segments_info = None

    lora_cfg = mcfg.get("lora")
    if lora_cfg:
        from peft import LoraConfig, TaskType, get_peft_model

        peft_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=list(lora_cfg.get("target_modules", ["q", "v"])),
        )
        model = get_peft_model(model, peft_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  LoRA: r={peft_config.r} alpha={peft_config.lora_alpha} "
              f"target={peft_config.target_modules} "
              f"trainable={trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    mode = dcfg.get("input_construction", "head_truncation")
    max_src, max_tgt = mcfg["max_source_length"], mcfg["max_target_length"]
    lead_sentences = int(dcfg.get("lead_sentences", 3))
    pre = preprocessing_from_config(cfg)
    print(f"  input format: task_prefix={pre['task_prefix']!r} append_eos={pre['append_eos']} "
          f"mode={mode!r}")

    def preprocess(batch):
        inputs = [format_source(s, mode=mode, tokenizer=tokenizer, max_source_length=max_src,
                                lead_sentences=lead_sentences, **pre) for s in batch["source"]]
        enc = tokenizer(inputs, max_length=max_src, truncation=True)
        labels = tokenizer(text_target=batch["reference"], max_length=max_tgt, truncation=True)
        enc["labels"] = labels["input_ids"]
        enc["length"] = [len(ids) for ids in enc["input_ids"]]
        return enc

    train_ds = Dataset.from_list(train_rows).map(
        preprocess, batched=True, remove_columns=["id", "source", "reference"]
    )
    eval_ds = Dataset.from_list(eval_rows).map(
        preprocess, batched=True, remove_columns=["id", "source", "reference"]
    )

    from src.eval.metrics import compute_rouge

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds < 0, tokenizer.pad_token_id, preds)
        labels = np.where(labels < 0, tokenizer.pad_token_id, labels)
        dec_p = tokenizer.batch_decode(preds, skip_special_tokens=True)
        dec_l = tokenizer.batch_decode(labels, skip_special_tokens=True)
        means = compute_rouge(dec_p, dec_l, "syllable").means
        return {k: round(v, 4) for k, v in means.items()}

    use_fp16, use_bf16, precision_why = resolve_precision(device, args.precision, tcfg)
    print(f"  precision: {precision_why}")

    max_steps = args.max_steps if args.max_steps is not None else tcfg.get("max_steps")
    max_steps = int(max_steps) if max_steps else -1

    eval_strategy = tcfg.get("eval_strategy", "epoch")
    save_strategy = tcfg.get("save_strategy", "epoch")
    eval_steps = tcfg.get("eval_steps")
    save_steps = tcfg.get("save_steps")

    if tcfg.get("warmup_ratio") is not None:
        warmup_kwargs = {"warmup_ratio": 0.0 if args.smoke else float(tcfg["warmup_ratio"])}
    else:
        warmup_kwargs = {"warmup_steps": 0 if args.smoke else int(tcfg.get("warmup_steps", 0))}

    targs = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        seed=seed,
        data_seed=seed,
        learning_rate=float(tcfg["learning_rate"]),
        optim=tcfg.get("optim", "adafactor"),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "constant_with_warmup"),
        **warmup_kwargs,
        per_device_train_batch_size=(SMOKE_BATCH if args.smoke
                                     else int(tcfg["per_device_train_batch_size"])),
        per_device_eval_batch_size=(SMOKE_BATCH if args.smoke
                                    else int(tcfg.get("per_device_eval_batch_size",
                                                      tcfg["per_device_train_batch_size"]))),
        gradient_accumulation_steps=1 if args.smoke else int(tcfg["gradient_accumulation_steps"]),
        num_train_epochs=SMOKE_EPOCHS if args.smoke else float(tcfg["num_train_epochs"]),
        max_steps=-1 if args.smoke else max_steps,
        label_smoothing_factor=float(tcfg.get("label_smoothing_factor", 0.0)),
        fp16=use_fp16,
        bf16=use_bf16,
        tf32=None if device == "cuda" else None,
        gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", False)),
        group_by_length=not args.smoke and bool(tcfg.get("group_by_length", True)),
        length_column_name="length",
        dataloader_num_workers=(SMOKE_WORKERS if args.smoke
                                else int(tcfg.get("dataloader_num_workers", 2))),
        dataloader_pin_memory=(device == "cuda"),
        dataloader_persistent_workers=(
            not args.smoke and int(tcfg.get("dataloader_num_workers", 2)) > 0
        ),
        predict_with_generate=True,
        generation_max_length=int(gcfg.get("max_new_tokens", max_tgt)),
        generation_num_beams=int(tcfg.get("eval_num_beams", 1)),
        eval_strategy="no" if args.smoke else eval_strategy,
        save_strategy="no" if args.smoke else save_strategy,
        **({"eval_steps": int(eval_steps)} if eval_steps and eval_strategy == "steps" else {}),
        **({"save_steps": int(save_steps)} if save_steps and save_strategy == "steps" else {}),
        save_total_limit=int(tcfg.get("save_total_limit", 2)),
        load_best_model_at_end=False if args.smoke else bool(tcfg.get("load_best_model_at_end")),
        metric_for_best_model=tcfg.get("metric_for_best_model", "rougeL"),
        greater_is_better=True,
        logging_steps=int(tcfg.get("logging_steps", 10)),
        report_to=[],
        use_cpu=(device == "cpu"),
    )

    if targs.n_gpu > 1:
        one_gpu = targs.per_device_train_batch_size * targs.gradient_accumulation_steps
        print(f"  DataParallel: {targs.n_gpu} GPUs, dataloader batch {targs.train_batch_size} "
              f"({targs.per_device_train_batch_size}/GPU) x {targs.gradient_accumulation_steps} "
              f"accumulation = effective batch "
              f"{targs.train_batch_size * targs.gradient_accumulation_steps} "
              f"(a single GPU gives {one_gpu}). To keep the recipe identical to a one-GPU run, "
              f"either halve gradient_accumulation_steps or set CUDA_VISIBLE_DEVICES=0.")

    rep_lambda = (args.repetition_penalty_lambda if args.repetition_penalty_lambda is not None
                 else float(tcfg.get("repetition_penalty_lambda", 0.0)))
    rep_window = int(tcfg.get("repetition_penalty_window", 0))
    trainer_cls = Seq2SeqTrainer
    trainer_extra_kwargs = {}
    if rep_lambda > 0:
        trainer_cls = make_repetition_penalty_trainer_cls(Seq2SeqTrainer)
        trainer_extra_kwargs = {
            "repetition_penalty_lambda": rep_lambda,
            "repetition_penalty_window": rep_window,
        }
        print(f"  repetition penalty: lambda={rep_lambda} window={rep_window or 'whole prefix'}")

    early_stopping_patience = tcfg.get("early_stopping_patience")
    early_stopping_cbs = []
    if early_stopping_patience and not args.smoke:
        from transformers import EarlyStoppingCallback

        if not targs.load_best_model_at_end:
            raise SystemExit(
                "training.early_stopping_patience requires load_best_model_at_end: true "
                "(the patience counter is measured against the best checkpoint)"
            )
        threshold = float(tcfg.get("early_stopping_threshold", 0.0))
        early_stopping_cbs = [EarlyStoppingCallback(
            early_stopping_patience=int(early_stopping_patience),
            early_stopping_threshold=threshold,
        )]
        print(f"  early stopping: patience={int(early_stopping_patience)} "
              f"evals without a >{threshold} gain in "
              f"eval_{targs.metric_for_best_model}")

    trainer = trainer_cls(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8),
        compute_metrics=compute_metrics,
        callbacks=([make_nan_guard()] if use_fp16 else [])
                  + early_stopping_cbs
                  + ([hub_sync.as_callback()] if hub_sync else []) or None,
        **trainer_extra_kwargs,
    )

    resume = args.resume
    if resume == "auto":
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume = str(ckpts[-1]) if ckpts else None
        print(f"  resume: {resume or 'no checkpoint found, starting fresh'}")

    t0 = time.time()
    with trusted_checkpoint_resume() if resume else nullcontext():
        train_result = trainer.train(resume_from_checkpoint=resume)
    train_secs = time.time() - t0
    steps = max(int(trainer.state.global_step), 1)
    seen = steps * targs.train_batch_size * targs.gradient_accumulation_steps
    print(f"  training finished in {train_secs / 60:.1f} min  "
          f"({steps} steps, {train_secs / steps:.2f} s/step, {seen / train_secs:.1f} ex/s)")
    print(f"  extrapolated: 1 epoch over {len(train_rows)} examples "
          f"= {len(train_rows) / (seen / train_secs) / 3600:.2f} h at this rate")

    run.save_log_history(trainer.state.log_history)
    series = split_log_history(trainer.state.log_history)
    best_eval = None
    if series["eval"]:
        key = f"eval_{targs.metric_for_best_model}"
        scored = [e for e in series["eval"] if key in e]
        if scored:
            best_eval = max(scored, key=lambda e: e[key])

    final_dir = out_dir / "final"
    if not args.smoke:
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        print(f"  saved final model to {final_dir}")
        if hub_sync:
            hub_sync.push_dir(final_dir, "final")
            hub_sync.push_dir(run.dir, f"runs/{run_id}")

    gen_split = dcfg.get("test_split", "test")
    gen_cap = args.gen_limit if args.gen_limit is not None else (SMOKE_EVAL if args.smoke else None)
    gen_rows = load_jsonl(data_dir / ds_name / f"{gen_split}.jsonl", gen_cap)
    print(f"  generating on {len(gen_rows)} {gen_split} items")

    model.eval()
    model.to(device)
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / f"{tag}.jsonl"
    bs = 8
    gen_autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )
    gen_kwargs = {
        "num_beams": int(gcfg.get("num_beams", 4)),
        "no_repeat_ngram_size": int(gcfg.get("no_repeat_ngram_size", 0)) or None,
        "length_penalty": float(gcfg.get("length_penalty", 1.0)),
        "min_new_tokens": gcfg.get("min_new_tokens") or None,
        "max_new_tokens": int(gcfg.get("max_new_tokens", max_tgt)),
        "early_stopping": bool(gcfg.get("early_stopping", False)),
    }
    print(f"  generate({', '.join(f'{k}={v}' for k, v in gen_kwargs.items())})")

    g0 = time.time()
    with out_path.open("w", encoding="utf-8") as fout:
        for i in range(0, len(gen_rows), bs):
            chunk = gen_rows[i : i + bs]
            enc = tokenizer(
                [format_source(r["source"], mode=mode, tokenizer=tokenizer,
                              max_source_length=max_src, lead_sentences=lead_sentences, **pre)
                 for r in chunk],
                max_length=max_src, truncation=True, padding=True, return_tensors="pt",
            ).to(device)
            with torch.no_grad(), gen_autocast:
                out = model.generate(**enc, **gen_kwargs)
            for row, text in zip(chunk, tokenizer.batch_decode(out, skip_special_tokens=True)):
                fout.write(json.dumps({
                    "id": row["id"], "reference": row["reference"],
                    "generated": text.strip(),
                }, ensure_ascii=False) + "\n")
    gen_secs = time.time() - g0

    run.save_summary({
        "run_id": run_id,
        "system_id": system_id,
        "smoke": args.smoke,
        "device": device,
        "seed": seed,
        "config_source": str(args.config),
        "model": mcfg["name_or_path"],
        "dataset": ds_name,
        "n_train": len(train_rows),
        "n_eval_in_loop": len(eval_rows),
        "n_generated": len(gen_rows),
        "gen_split": gen_split,
        "input_construction": mode,
        "lead_sentences": lead_sentences if mode != "head_truncation" else None,
        "lora": lora_cfg,
        "coverage": coverage_cfg,
        "coverage_applied": coverage_info,
        "segments": segments_cfg,
        "segments_applied": segments_info,
        "repetition_penalty_lambda": rep_lambda,
        "repetition_penalty_window": rep_window if rep_lambda > 0 else None,
        "task_prefix": pre["task_prefix"],
        "append_eos": pre["append_eos"],
        "dropout_rate": getattr(model.config, "dropout_rate", None),
        "max_source_length": max_src,
        "max_target_length": max_tgt,
        "decoding": gen_kwargs,
        "hyperparameters": tcfg,
        "fp16_effective": use_fp16,
        "resumed_from": resume,
        "global_step": int(trainer.state.global_step),
        "epochs_completed": float(trainer.state.epoch or 0.0),
        "train_runtime_sec": round(train_secs, 1),
        "generate_runtime_sec": round(gen_secs, 1),
        "train_loss_final": train_result.metrics.get("train_loss"),
        "best_eval": best_eval,
        "n_train_log_events": len(series["train"]),
        "n_eval_log_events": len(series["eval"]),
        "predictions_path": str(out_path),
        "checkpoint_dir": str(out_dir),
        "final_model_dir": str(final_dir) if not args.smoke else None,
    })

    if hub_sync:
        hub_sync.push_dir(run.dir, f"runs/{run_id}")
        hub_sync.push_dir(out_path.parent, "predictions")

    print(f"  wrote {out_path}")
    print(f"  run artifacts: {run.dir}")
    print(f"\nnext: python -m src.eval.score --predictions {out_path} --notes 'run_id={run_id}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
