"""Pull the checkpoint that a Kaggle/Colab run is mirroring to the Hub down to this machine."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.hub_sync import (
    REMOTE_CKPT,
    materialize_checkpoint,
    resolve_token,
)


def pull_once(repo: str, dest: Path, token: str | None, include_runs: bool) -> str | None:
    from huggingface_hub import snapshot_download

    patterns = [f"{REMOTE_CKPT}/**", "final/**"]
    if include_runs:
        patterns.append("runs/**")
    snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=patterns, token=token)
    ckpt = materialize_checkpoint(dest)
    return ckpt.name if ckpt else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="Hub repo id used as --hub-repo when training")
    ap.add_argument("--dest", type=Path, required=True, help="local directory to mirror into")
    ap.add_argument("--watch", type=int, default=0,
                    help="seconds between polls; 0 (default) = download once and exit")
    ap.add_argument("--no-runs", action="store_true",
                    help="skip runs/ artifacts (config, log_history, summary, curves)")
    ap.add_argument("--token", default=None, help="Hub token; defaults to HF_TOKEN in the env")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    token = resolve_token(args.token)
    api = HfApi(token=token)
    args.dest.mkdir(parents=True, exist_ok=True)
    seen_sha = None

    while True:
        stamp = time.strftime("%H:%M:%S")
        try:
            sha = api.repo_info(args.repo, token=token).sha
            if sha == seen_sha:
                print(f"[{stamp}] no new commit ({sha[:8]})")
            else:
                name = pull_once(args.repo, args.dest, token, include_runs=not args.no_runs)
                seen_sha = sha
                print(f"[{stamp}] {args.dest}: {name or 'nothing mirrored yet'} ({sha[:8]})")
        except Exception as exc:
            print(f"[{stamp}] pull failed ({type(exc).__name__}: {exc})")
        if not args.watch:
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    sys.exit(main())
