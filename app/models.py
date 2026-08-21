"""Model registry and inference for the TL;DR demo."""

from __future__ import annotations

import re
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.extractive import lead_n, split_sentences, textrank

EQUALIZED_DECODING = {
    "num_beams": 4,
    "length_penalty": 1.0,
    "max_new_tokens": 256,
    "early_stopping": True,
}

XLSUM_X2_DIR = REPO_ROOT / "checkpoints" / "final_xlsum_x2"
XLSUM_BASELINE_DIR = REPO_ROOT / "checkpoints" / "final_xlsum_baseline_new"

XLSUM_X2_HF = "HoangQuocViet25/nlp-btl-xlsum-x2"
XLSUM_BASELINE_HF = "HoangQuocViet25/nlp-btl-xlsum-baseline"

XLSUM_X4_HF = "HoangQuocViet25/nlp-btl-xlsum-x4"
XLSUM_X4PLUS2_HF = "HoangQuocViet25/nlp-btl-xlsum-x4plus2"
XLSUM_X5_HF = "HoangQuocViet25/nlp-btl-xlsum-x5"
XLSUM_X5PLUS2_HF = "HoangQuocViet25/nlp-btl-xlsum-x5plus2"
WIKILINGUA_B_HF = "HoangQuocViet25/nlp-btl-wikilingua-b"
WIKILINGUA_X2_HF = "HoangQuocViet25/nlp-btl-wikilingua-x2"
WIKILINGUA_X5PLUS2_HF = "HoangQuocViet25/nlp-btl-wikilingua-x5plus2"

CONFIGS = REPO_ROOT / "configs"


def arch_patch_supported() -> bool:
    """Is the running interpreter one whose T5Attention the X4/X5 patches were copied from?"""
    import transformers

    from src.models.coverage_attention import SUPPORTED_TRANSFORMERS

    return any(transformers.__version__.startswith(v) for v in SUPPORTED_TRANSFORMERS)


def arch_unsupported_message() -> str:
    import transformers

    return (
        f"Hệ này cần transformers được ghim trong requirements.txt, nhưng môi trường đang "
        f"chạy có transformers {transformers.__version__}. Gần như chắc chắn là app được "
        f"khởi động bằng python hệ thống thay vì venv của đồ án — chạy lại bằng "
        f"`./run.sh -m app.server`. (Các hệ trích và các checkpoint không sửa kiến trúc vẫn "
        f"chạy bình thường ở mọi phiên bản.)"
    )


@dataclass
class Model:
    id: str
    name: str
    kind: str
    origin: str
    tagline: str
    detail: str
    trained_on: str
    output_shape: str
    runner: Callable[[str], str] | None = None
    hf_id: str | None = None
    local_dir: Path | None = None
    arch_config: Path | None = None
    test_scores: dict = field(default_factory=dict)

    @property
    def local_weights(self) -> bool:
        return self.local_dir is not None and (self.local_dir / "model.safetensors").exists()

    @property
    def available(self) -> bool:
        """Can this system run at all? False only greys the card out in the UI."""
        if self.arch_config is not None and not arch_patch_supported():
            return False
        return self.runner is not None or self.local_weights or self.hf_id is not None

    @property
    def needs_download(self) -> bool:
        """True when the first request will pull ~900MB from the Hub before it can answer."""
        if self.local_weights or self.hf_id is None:
            return False
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return True
        return try_to_load_from_cache(self.hf_id, "model.safetensors") is None

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "origin": self.origin,
            "tagline": self.tagline,
            "detail": self.detail,
            "trained_on": self.trained_on,
            "output_shape": self.output_shape,
            "available": self.available,
            "needs_download": self.needs_download,
            "test_scores": self.test_scores,
        }


def _summarize_lead3(text: str) -> str:
    sents = split_sentences(text)
    return " ".join(sents[i] for i in lead_n(sents, 3))


def _summarize_textrank(text: str) -> str:
    sents = split_sentences(text)
    return " ".join(sents[i] for i in textrank(sents, 3))


_LOADED: dict[str, tuple] = {}

_INFER_LOCK = threading.Lock()


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _rebuild_architecture(model: Model, net, tok, src: str) -> str:
    """Re-apply X4/X5's added modules, then re-load the raw weights into them."""
    import yaml

    mcfg = yaml.safe_load(model.arch_config.read_text(encoding="utf-8"))["model"]
    coverage, segments = mcfg.get("coverage"), mcfg.get("segments")
    if coverage:
        from src.models.coverage_attention import apply_coverage_attention

        info = apply_coverage_attention(net, coverage)
        marker, label = "coverage_gate", f"coverage attention, {info['n_layers_patched']} layers"
    elif segments:
        from src.models.segment_grounding import apply_segment_grounding

        info = apply_segment_grounding(net, segments, tok)
        marker, label = "segment_grounding", f"segment grounding, mode={info['mode']}"
    else:
        raise ValueError(
            f"{model.id}: arch_config={model.arch_config} has neither model.coverage nor "
            "model.segments, so it is not an architecture-modified system. Drop arch_config."
        )

    local = Path(src) / "model.safetensors"
    if local.exists():
        weights = str(local)
    else:
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(src, "model.safetensors")

    from safetensors.torch import load_file as load_safetensors

    missing, _ = net.load_state_dict(load_safetensors(weights), strict=False)
    absent = [k for k in missing if marker in k]
    if absent:
        raise FileNotFoundError(
            f"{model.id}: {src} has no {marker} weights ({len(absent)} keys missing) but "
            f"{model.arch_config.name} requests that architecture. This checkpoint was "
            "trained without it, or saved by a different architecture revision."
        )
    return label


def _load(model: Model):
    if model.id in _LOADED:
        return _LOADED[model.id]
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if model.arch_config is not None and not arch_patch_supported():
        raise RuntimeError(f"{model.name}: {arch_unsupported_message()}")

    src = str(model.local_dir) if model.local_weights else model.hf_id
    tok = AutoTokenizer.from_pretrained(src)
    net = AutoModelForSeq2SeqLM.from_pretrained(src)
    if model.arch_config is not None:
        print(f"  {model.id}: {_rebuild_architecture(model, net, tok, src)}", flush=True)
    net = net.eval().to(_pick_device())
    _LOADED[model.id] = (tok, net, torch)
    return _LOADED[model.id]


def _summarize_seq2seq(model: Model, text: str) -> str:
    with _INFER_LOCK:
        tok, net, torch = _load(model)
        enc = tok(text.strip() + "</s>", return_tensors="pt", truncation=True, max_length=1024)
        enc = {k: v.to(net.device) for k, v in enc.items()}
        with torch.no_grad():
            out = net.generate(**enc, **EQUALIZED_DECODING)
        return tok.decode(out[0], skip_special_tokens=True).strip()


def _load_test_scores() -> dict[str, dict]:
    """Pull the headline numbers straight out of results/runs.csv."""
    import csv

    wanted = {
        "S0.wikilingua": "S0", "S1.wikilingua": "S1",
        "B0": "B0", "X2@xlsum": "X2@xlsum", "baseline@xlsum_new": "baseline@xlsum",
        "X4@xlsum": "X4@xlsum", "X4+2@xlsum": "X4+2@xlsum",
        "X5@xlsum": "X5@xlsum", "X5+2@xlsum": "X5+2@xlsum",
        "X2": "X2@wikilingua", "X5+2": "X5+2@wikilingua",
        "B@wikilingua_new": "B@wikilingua",
    }
    out: dict[str, dict] = {}
    path = REPO_ROOT / "results" / "runs.csv"
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = wanted.get(row["system_id"])
            if not key:
                continue

            def num(field):
                try:
                    return round(float(row[field]), 2)
                except (ValueError, KeyError, TypeError):
                    return None

            out[key] = {
                "dataset": row["dataset"],
                "n_items": row["n_items"],
                "rouge1": num("rouge1_syl"),
                "rouge2": num("rouge2_syl"),
                "rougeL": num("rougeL_syl"),
                "novel_2gram": num("novel_2gram"),
                "repeated_3gram": num("repeated_3gram"),
                "gen_len": num("gen_len_mean"),
            }
    return out


_SCORES = _load_test_scores()

REGISTRY: list[Model] = [
    Model(
        id="S0",
        name="Lead-3",
        kind="extractive",
        origin="baseline",
        tagline="Ba câu đầu tiên",
        detail="Trích ba câu đầu của văn bản. Không có mô hình học máy nào ở đây — đây là "
               "ngưỡng sàn (floor) mà mọi hệ thống tóm tắt phải vượt qua.",
        trained_on="—",
        output_shape="3 câu, trích nguyên văn",
        runner=_summarize_lead3,
        test_scores=_SCORES.get("S0", {}),
    ),
    Model(
        id="S1",
        name="TextRank",
        kind="extractive",
        origin="baseline",
        tagline="Trích câu theo độ trung tâm",
        detail="Đồ thị tương đồng TF-IDF + PageRank, chọn 3 câu trung tâm nhất rồi trả về "
               "theo đúng thứ tự xuất hiện. Cùng số câu với Lead-3 để so sánh công bằng.",
        trained_on="—",
        output_shape="3 câu, trích nguyên văn",
        runner=_summarize_textrank,
        test_scores=_SCORES.get("S1", {}),
    ),
    Model(
        id="baseline@xlsum",
        name="Baseline @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="baseline",
        tagline="ViT5-base fine-tune trên XL-Sum, không can thiệp",
        detail="Mô hình nhóm fine-tune từ VietAI/vit5-base trên XL-Sum tiếng Việt, không có "
               "can thiệp nào thêm. Đây là hệ đối chứng (`baseline@xlsum_new` — "
               "`docs/XLSUM_SETUP.md`) mà mọi can thiệp X* trên XL-Sum được so sánh vào.",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        local_dir=XLSUM_BASELINE_DIR,
        hf_id=XLSUM_BASELINE_HF,
        test_scores=_SCORES.get("baseline@xlsum", {}),
    ),
    Model(
        id="X2@xlsum",
        name="X2 @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="ViT5-base + unlikelihood repetition loss",
        detail="Mô hình nhóm fine-tune từ VietAI/vit5-base trên XL-Sum tiếng Việt, cộng "
               "thêm can thiệp X2: phạt lặp n-gram ngay trong hàm mất mát khi huấn luyện. "
               "Trên WikiLingua, X2 giảm tỉ lệ lặp 3-gram 0.169 → 0.086 và tăng +0.58 "
               "ROUGE-L. (Con số này phải khớp với Bảng 4.1 của báo cáo: cùng hệ đối chứng "
               "B@wikilingua_new, cùng cách tách từ `paper`, không kèm khoảng tin cậy.)",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        local_dir=XLSUM_X2_DIR,
        hf_id=XLSUM_X2_HF,
        test_scores=_SCORES.get("X2@xlsum", {}),
    ),
    Model(
        id="X4@xlsum",
        name="X4 @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="ViT5-base + cross-attention có coverage",
        detail="Can thiệp X4: cross-attention của decoder mang thêm một trạng thái coverage "
               "ngay trong công thức tính điểm chú ý, để mô hình biết vùng nào của bài đã "
               "dùng rồi (`src/models/coverage_attention.py`, 18.576 tham số = 0,008% mô "
               "hình). Không thêm hàm mất mát nào. X4 không có mặt vì tự nó thắng — trên "
               "WikiLingua nó nằm trong khoảng nhiễu checkpoint và được báo cáo là không kết "
               "luận được; nó là ô đối chứng làm cho X4+2 diễn giải được "
               "(`docs/XLSUM_SETUP.md` §7). Đây là bản chạy `X4@xlsum` (7 epoch), "
               "**không phải** `X4@xlsum_new` — hai lần huấn luyện khác nhau.",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        hf_id=XLSUM_X4_HF,
        arch_config=CONFIGS / "xlsum" / "X4.yaml",
        test_scores=_SCORES.get("X4@xlsum", {}),
    ),
    Model(
        id="X4+2@xlsum",
        name="X4+2 @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="Chồng X4 (kiến trúc) lên X2 (hàm mất mát)",
        detail="Bản chồng hai can thiệp: cross-attention có coverage của X4 cộng hàm mất mát "
               "unlikelihood của X2, đúng một trường khác so với `configs/xlsum/X4.yaml` "
               "(`repetition_penalty_lambda: 0.0 → 1.0`). Câu hỏi nó trả lời là "
               "**X4+2 − X2**: kiến trúc có thêm được gì trên nền hàm mất mát không? — "
               "chứ không phải X4+2 − baseline. Trên WikiLingua câu trả lời là không "
               "(+0,15 [−0,12, +0,43] ROUGE-L, khoảng tin cậy chứa 0).",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        hf_id=XLSUM_X4PLUS2_HF,
        arch_config=CONFIGS / "xlsum" / "X4+2.yaml",
        test_scores=_SCORES.get("X4+2@xlsum", {}),
    ),
    Model(
        id="X5@xlsum",
        name="X5 @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="ViT5-base + neo theo đoạn (segment grounding)",
        detail="Can thiệp X5: gộp các vị trí nguồn thành đoạn, cho decoder chú ý theo **đoạn "
               "trước rồi mới tới token**, kèm coverage ở mức đoạn "
               "(`src/models/segment_grounding.py`, ~1,4M tham số mới). Không thêm hàm mất "
               "mát. ⚠ **Bản chạy này lệch chế độ huấn luyện so với cả nhánh XL-Sum**: "
               "effective batch 64 / 1.750 bước, trong khi mọi hệ XL-Sum khác chạy effective "
               "batch ~4 với 20–37 nghìn bước. Điểm của nó được ghi vào registry cho đủ, "
               "**không dùng để so trực tiếp** với các thẻ XL-Sum còn lại "
               "(`results/XLSUM_BASELINE_AMBIGUITY.md`).",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        hf_id=XLSUM_X5_HF,
        arch_config=CONFIGS / "xlsum" / "X5.yaml",
        test_scores=_SCORES.get("X5@xlsum", {}),
    ),
    Model(
        id="X5+2@xlsum",
        name="X5+2 @ XL-Sum (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="Chồng X5 (kiến trúc) lên X2 (hàm mất mát)",
        detail="Neo theo đoạn của X5 cộng hàm mất mát unlikelihood của X2, đúng một trường "
               "khác so với `configs/xlsum/X5.yaml`. Cùng dạng câu hỏi như X4+2: so với X2 "
               "thì phần kiến trúc có đóng góp gì không. Khác với thẻ X5 bên trên, bản chạy "
               "này **nằm đúng chế độ huấn luyện** của nhánh XL-Sum nên so được với "
               "`baseline@xlsum` và `X2@xlsum`.",
        trained_on="XL-Sum tiếng Việt (32k bài BBC)",
        output_shape="1 câu, kiểu sapo báo chí",
        hf_id=XLSUM_X5PLUS2_HF,
        arch_config=CONFIGS / "xlsum" / "X5+2.yaml",
        test_scores=_SCORES.get("X5+2@xlsum", {}),
    ),
    Model(
        id="B@wikilingua",
        name="B @ WikiLingua (nhóm huấn luyện)",
        kind="abstractive",
        origin="baseline",
        tagline="ViT5-base fine-tune trên WikiLingua, không can thiệp",
        detail="Hệ đối chứng của **benchmark chính**: ViT5-base fine-tune trên WikiLingua "
               "tiếng Việt, không can thiệp gì thêm. Toàn bộ chương phân tích lỗi và mọi "
               "delta của nhánh WikiLingua đều đo so với nó. Trọng số là bản chạy "
               "`B@wikilingua_new` — lần chạy 10 epoch có hồ sơ huấn luyện đầy đủ, tức là "
               "bản mà `results/XSERIES_VS_BASELINE.md` §1 chỉ định, **không phải** bản "
               "`B@wikilingua` đã khai tử. Điểm hiện dưới đây đọc từ dòng "
               "`B@wikilingua_new` của `results/runs.csv`.",
        trained_on="WikiLingua tiếng Việt (13.7k bài WikiHow)",
        output_shape="vài câu, kiểu hướng dẫn từng bước",
        hf_id=WIKILINGUA_B_HF,
        test_scores=_SCORES.get("B@wikilingua", {}),
    ),
    Model(
        id="X2@wikilingua",
        name="X2 @ WikiLingua (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="ViT5-base + unlikelihood repetition loss",
        detail="Chính là can thiệp X2 nhưng trên **benchmark chính** của đồ án: ViT5-base "
               "fine-tune trên WikiLingua tiếng Việt, phạt lặp n-gram ngay trong hàm mất mát. "
               "Đây là bản chạy mà con số trong báo cáo lấy ra: lặp 3-gram 0,169 → 0,086 và "
               "+0,58 ROUGE-L so với hệ đối chứng `B@wikilingua_new`. Cùng ý tưởng với thẻ "
               "`X2@xlsum`, khác dữ liệu — **không so điểm chéo hai thẻ này**, WikiLingua và "
               "XL-Sum khác miền và khác độ khó.",
        trained_on="WikiLingua tiếng Việt (13.7k bài WikiHow)",
        output_shape="vài câu, kiểu hướng dẫn từng bước",
        hf_id=WIKILINGUA_X2_HF,
        test_scores=_SCORES.get("X2@wikilingua", {}),
    ),
    Model(
        id="X5+2@wikilingua",
        name="X5+2 @ WikiLingua (nhóm huấn luyện)",
        kind="abstractive",
        origin="ours",
        tagline="Neo theo đoạn + unlikelihood, trên benchmark chính",
        detail="Bản chồng X5 (neo theo đoạn) và X2 (hàm mất mát chống lặp) trên WikiLingua. "
               "Đây là nửa còn lại của bảng 2×2 mà báo cáo dùng để tách công của kiến trúc "
               "khỏi công của hàm mất mát: λ=0/không kiến trúc là `B@wikilingua_new`, "
               "λ=1/không kiến trúc là `X2`, λ=0/có kiến trúc là `X5`, và ô này là "
               "λ=1/có kiến trúc.",
        trained_on="WikiLingua tiếng Việt (13.7k bài WikiHow)",
        output_shape="vài câu, kiểu hướng dẫn từng bước",
        hf_id=WIKILINGUA_X5PLUS2_HF,
        arch_config=CONFIGS / "X5+2.yaml",
        test_scores=_SCORES.get("X5+2@wikilingua", {}),
    ),
]

BY_ID = {m.id: m for m in REGISTRY}


def summarize(model_id: str, text: str) -> dict:
    """Run one system on one document. Returns the summary plus timing."""
    model = BY_ID.get(model_id)
    if model is None:
        raise KeyError(model_id)
    if not model.available:
        if model.arch_config is not None and not arch_patch_supported():
            raise RuntimeError(f"{model.name}: {arch_unsupported_message()}")
        raise FileNotFoundError(
            f"{model.name}: không tìm thấy trọng số ở {model.local_dir} và cũng không có "
            "bản trên Hugging Face. Xem app/README.md."
        )
    t0 = time.time()
    if model.runner is not None:
        summary = model.runner(text)
    else:
        summary = _summarize_seq2seq(model, text)
    return {"summary": summary, "elapsed_ms": int((time.time() - t0) * 1000)}


_WORD = re.compile(r"\w+", re.UNICODE)


def nfc(text: str) -> str:
    """Compose to NFC before anything tokenizes the string."""
    return unicodedata.normalize("NFC", text)


def _fold(word: str) -> str:
    """NFC, lowercase, and strip Vietnamese tone marks -- for membership testing only."""
    decomposed = unicodedata.normalize("NFD", nfc(word).lower())
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return stripped.replace("đ", "d")


def _tokens(text: str) -> list[str]:
    return [_fold(w) for w in _WORD.findall(nfc(text))]


def analyze(source: str, summary: str) -> dict:
    """The diagnostics the report actually argues from, computed live for one pair."""
    source, summary = nfc(source), nfc(summary)
    src_tokens = set(_tokens(source))

    segments: list[dict] = []
    cursor = 0
    lowered: list[str] = []
    unsupported_flags: list[bool] = []
    for match in _WORD.finditer(summary):
        if match.start() > cursor:
            segments.append({"t": summary[cursor:match.start()], "w": False, "u": False})
        word = match.group()
        low = _fold(word)
        is_content = len(low) > 1
        flag = is_content and low not in src_tokens
        segments.append({"t": word, "w": is_content, "u": flag})
        if is_content:
            lowered.append(low)
            unsupported_flags.append(flag)
        cursor = match.end()
    if cursor < len(summary):
        segments.append({"t": summary[cursor:], "w": False, "u": False})

    content = lowered
    unsupported = [i for i, f in enumerate(unsupported_flags) if f]

    all_toks = _tokens(summary)
    grams = [tuple(all_toks[i:i + 3]) for i in range(len(all_toks) - 2)]
    repeated_3gram = 0.0 if not grams else round(1 - len(set(grams)) / len(grams), 4)

    src_words = len(source.split())
    sum_len = len(summary.split())
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if s]

    return {
        "words": sum_len,
        "sentences": len(sentences),
        "compression": round(sum_len / src_words, 4) if src_words else 0.0,
        "repeated_3gram": repeated_3gram,
        "unsupported_rate": round(len(unsupported) / len(content), 4) if content else 0.0,
        "unsupported_count": len(unsupported),
        "content_count": len(content),
        "segments": segments,
        "raw": summary,
    }
