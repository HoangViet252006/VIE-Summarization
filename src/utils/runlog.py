"""Per-run artifacts: everything later analysis needs, written identically everywhere."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = REPO_ROOT / "results" / "runs"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def make_run_id(system_id: str, smoke: bool = False) -> str:
    """Stable, sortable, collision-resistant enough for a 4-person project."""
    return f"{system_id}{'-smoke' if smoke else ''}-{utc_stamp()}"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_info() -> dict[str, Any]:
    """Which commit produced this run, and was the tree dirty when it did?"""
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "dirty_files": status.splitlines()[:20] if status else [],
    }


def env_snapshot(device: str | None = None) -> dict[str, Any]:
    """Interpreter, libraries, and accelerator. Recorded for every run, local or Colab."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device_requested": device,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_total_memory_gb"] = round(props.total_memory / 1024**3, 2)
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as exc:
        info["torch"] = f"<unavailable: {exc}>"

    for mod in ("transformers", "datasets", "tokenizers", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None

    info["git"] = git_info()
    return info


def set_determinism(seed: int) -> dict[str, Any]:
    """Seed everything and prefer deterministic kernels where it is free to do so."""
    import numpy as np
    import torch
    from transformers import set_seed

    set_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    applied = {"seed": seed, "transformers_set_seed": True}

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        applied["cudnn_deterministic"] = True
        applied["cudnn_benchmark"] = False

    applied["torch_use_deterministic_algorithms"] = False
    applied["note"] = "protocol-identical across devices; not bitwise-identical (see module docstring)"
    return applied


@dataclass
class RunArtifacts:
    """Owns one `results/runs/<run_id>/` directory."""

    run_id: str
    dir: Path

    @classmethod
    def create(cls, run_id: str, root: Path | None = None) -> "RunArtifacts":
        root = root or DEFAULT_RUN_ROOT
        d = root / run_id
        d.mkdir(parents=True, exist_ok=True)
        return cls(run_id=run_id, dir=d)

    def _write_json(self, name: str, payload: Any) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def save_config(self, cfg: dict, source_path: Path | None = None) -> Path:
        """Snapshot the config VALUES, not a pointer to a file that may change later."""
        import yaml

        p = self.dir / "config.yaml"
        header = f"# snapshot for run {self.run_id}\n"
        if source_path is not None:
            header += f"# source: {source_path}\n"
        p.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return p

    def save_env(self, device: str, determinism: dict | None = None) -> Path:
        payload = env_snapshot(device)
        if determinism:
            payload["determinism"] = determinism
        return self._write_json("env.json", payload)

    def save_log_history(self, log_history: list[dict]) -> Path:
        """Trainer's own log stream: per-step training loss and per-epoch eval metrics."""
        p = self.dir / "log_history.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for entry in log_history:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return p

    def save_summary(self, payload: dict) -> Path:
        return self._write_json("summary.json", payload)

    def __str__(self) -> str:
        return str(self.dir.relative_to(REPO_ROOT) if self.dir.is_relative_to(REPO_ROOT) else self.dir)


def split_log_history(log_history: list[dict]) -> dict[str, list[dict]]:
    """Separate the Trainer log stream into the two series the report needs."""
    train = [e for e in log_history if "loss" in e and "eval_loss" not in e]
    evals = [e for e in log_history if any(k.startswith("eval_") for k in e)]
    return {"train": train, "eval": evals}
