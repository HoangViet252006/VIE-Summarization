"""TL;DR tiếng Việt — demo server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import models as registry

app = FastAPI(title="TL;DR tiếng Việt", docs_url="/api/docs")

MAX_CHARS = 20_000


class SummarizeRequest(BaseModel):
    text: str
    models: list[str]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")


@app.get("/api/models")
def list_models() -> JSONResponse:
    return JSONResponse([m.to_json() for m in registry.REGISTRY])


@app.get("/api/samples")
def samples() -> JSONResponse:
    path = APP_DIR / "samples.json"
    if not path.exists():
        return JSONResponse([])
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.post("/api/summarize")
def summarize(req: SummarizeRequest) -> JSONResponse:
    text = (req.text or "").strip()
    if not text:
        return JSONResponse({"error": "Chưa có văn bản đầu vào."}, status_code=400)
    if len(text) > MAX_CHARS:
        return JSONResponse(
            {"error": f"Văn bản quá dài ({len(text):,} ký tự, tối đa {MAX_CHARS:,})."},
            status_code=400,
        )

    results = []
    for model_id in req.models:
        model = registry.BY_ID.get(model_id)
        if model is None:
            results.append({"model": model_id, "error": "Không có hệ thống này."})
            continue
        try:
            out = registry.summarize(model_id, text)
            stats = registry.analyze(text, out["summary"])
            results.append({"model": model_id, "elapsed_ms": out["elapsed_ms"], **stats})
        except Exception as exc:
            results.append({"model": model_id, "error": f"{type(exc).__name__}: {exc}"})

    return JSONResponse({
        "source_words": len(text.split()),
        "source_chars": len(text),
        "results": results,
    })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    import uvicorn

    print("  đang khởi động bộ tách câu tiếng Việt…")
    registry.summarize("S0", "Xin chào. Đây là câu thứ hai.")

    print(f"  TL;DR tiếng Việt  ->  http://{args.host}:{args.port}")

    arch_ok = registry.arch_patch_supported()
    if not arch_ok:
        print("\n  !! " + registry.arch_unsupported_message() + "\n")

    for m in registry.REGISTRY:
        mark = "ok " if m.available else "!! "
        if m.arch_config is not None and not arch_ok:
            note = "  (tắt: sai phiên bản transformers — chạy bằng ./run.sh)"
        elif not m.available:
            note = "  (thiếu trọng số — xem app/README.md)"
        elif m.needs_download:
            note = f"  (sẽ tải ~900MB từ {m.hf_id} ở request đầu tiên)"
        else:
            note = ""
        print(f"   {mark}{m.id:16s} {m.name}{note}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
