"""Mirror training checkpoints to a Hugging Face Hub repo so a killed session costs nothing."""

from __future__ import annotations

import os
import time
from pathlib import Path

STATE_ONLY_PATTERNS = ["optimizer.pt", "scheduler.pt", "rng_state*.pth", "*.distcp"]

REMOTE_CKPT = "last-checkpoint"


def resolve_token(explicit: str | None = None) -> str | None:
    """Find a Hub write token without ever putting one in a notebook cell."""
    if explicit:
        return explicit
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Newest `checkpoint-N` in `out_dir` by step number (not by mtime — resume rewrites mtimes)."""
    ckpts = [p for p in Path(out_dir).glob("checkpoint-*") if p.is_dir()]
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1]))


class HubCheckpointSync:
    """Upload the newest local checkpoint to `repo_id` after every `Trainer` save."""

    def __init__(self, repo_id: str, out_dir: Path, token: str | None = None,
                 private: bool = True, weights_only: bool = False,
                 run_id: str | None = None):
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.out_dir = Path(out_dir)
        self.token = resolve_token(token)
        self.weights_only = weights_only
        self.run_id = run_id
        self.api = HfApi(token=self.token)
        if not self.token:
            raise RuntimeError(
                "no Hugging Face token found. Set HF_TOKEN in the environment, or add a "
                "secret named HF_TOKEN under Kaggle's Add-ons > Secrets, then re-run.")
        self.api.create_repo(repo_id, private=private, exist_ok=True)
        print(f"  hub sync: -> https://huggingface.co/{repo_id} "
              f"(private={private}, weights_only={weights_only})")

    def push(self, tag: str = "") -> None:
        ckpt = latest_checkpoint(self.out_dir)
        if ckpt is None:
            print("  hub sync: no local checkpoint yet, nothing to push")
            return
        t0 = time.time()
        try:
            self.api.upload_folder(
                repo_id=self.repo_id,
                folder_path=str(ckpt),
                path_in_repo=REMOTE_CKPT,
                delete_patterns=["**"],
                ignore_patterns=STATE_ONLY_PATTERNS if self.weights_only else None,
                commit_message=f"{self.run_id or 'run'}: {ckpt.name}{(' ' + tag) if tag else ''}",
            )
            mb = sum(f.stat().st_size for f in ckpt.rglob("*") if f.is_file()) / 1e6
            print(f"  hub sync: pushed {ckpt.name} ({mb:.0f} MB) in {time.time() - t0:.0f}s",
                  flush=True)
        except Exception as exc:
            print(f"  hub sync: FAILED for {ckpt.name} ({type(exc).__name__}: {exc}). "
                  f"Training continues; the next epoch retries.", flush=True)

    def push_dir(self, local_dir: Path, path_in_repo: str) -> None:
        """Mirror any directory (the run artifacts, the `final/` model) to the same repo."""
        local_dir = Path(local_dir)
        if not local_dir.exists():
            return
        try:
            self.api.upload_folder(
                repo_id=self.repo_id,
                folder_path=str(local_dir),
                path_in_repo=path_in_repo,
                commit_message=f"{self.run_id or 'run'}: {path_in_repo}",
            )
            print(f"  hub sync: pushed {path_in_repo}")
        except Exception as exc:
            print(f"  hub sync: upload of {path_in_repo} FAILED "
                  f"({type(exc).__name__}: {exc})")

    def as_callback(self):
        from transformers import TrainerCallback

        sync = self

        class _HubSyncCallback(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                if state.is_world_process_zero:
                    sync.push(tag=f"epoch {state.epoch:.2f}" if state.epoch else "")

        return _HubSyncCallback()


def materialize_checkpoint(dest: Path) -> Path | None:
    """Rename a downloaded `last-checkpoint/` to `checkpoint-<global_step>/`."""
    import json

    dest = Path(dest)
    src = dest / REMOTE_CKPT
    if not src.is_dir():
        return latest_checkpoint(dest)

    state = src / "trainer_state.json"
    if not state.exists():
        print(f"  hub sync: {src} has no trainer_state.json — refusing to guess its step; "
              f"pass --resume {src} explicitly if you trust it")
        return latest_checkpoint(dest)

    step = int(json.loads(state.read_text())["global_step"])
    target = dest / f"checkpoint-{step}"
    if target.exists():
        return latest_checkpoint(dest)
    src.rename(target)
    return target


def pull_latest_checkpoint(repo_id: str, out_dir: Path, token: str | None = None) -> Path | None:
    """Download the mirrored checkpoint into `out_dir` so `--resume auto` can find it."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    out_dir = Path(out_dir)
    local = latest_checkpoint(out_dir)
    if local is not None:
        print(f"  hub sync: local checkpoint {local.name} already present, skipping pull")
        return local

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(out_dir),
            allow_patterns=[f"{REMOTE_CKPT}/**"],
            token=resolve_token(token),
        )
    except RepositoryNotFoundError:
        print(f"  hub sync: repo {repo_id} does not exist yet — starting fresh")
        return None
    except Exception as exc:
        print(f"  hub sync: pull FAILED ({type(exc).__name__}: {exc}) — starting fresh")
        return None

    pulled = materialize_checkpoint(out_dir)
    print(f"  hub sync: pulled {pulled.name if pulled else 'nothing'} from {repo_id}")
    return pulled


def prune_hint(repo_id: str) -> str:
    return (f"Hub git history keeps superseded checkpoint blobs even though the tip holds "
            f"only one. If {repo_id} grows past your storage quota, delete and recreate it "
            f"between runs, or use `huggingface-cli repo-files {repo_id} delete '*'`.")
