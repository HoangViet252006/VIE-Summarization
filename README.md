# Vietnamese Text Summarization

Abstractive summarization for Vietnamese. Fine-tunes [`VietAI/vit5-base`](https://huggingface.co/VietAI/vit5-base)
as a baseline, then adds coverage- and redundancy-aware cross-attention to reduce content
omission and repetition.

Natural Language Processing course project, VNU University of Engineering and Technology.

## Team

- Hoàng Quốc Việt — 24020359
- Nguyễn Tùng Dương — 24020106
- Đặng Anh Phương — 24020277

Supervisor: Dr. Trần Hồng Việt

## Project Materials

The main deliverables are provided in the repository:

## Report and Presentation

- [`CoRAS_report.pdf`](CoRAS_report.pdf) — Project report
- [`CoRAS_presentation.pptx`](CoRAS_presentation.pptx) — Presentation slides


## Systems

| ID | Name |
|---|---|
| `S0` | Lead-3 |
| `S1` | TextRank |
| `B` | Baseline (fine-tuned ViT5-base) |
| `X1` | Salience-guided input selection |
| `X2` | Redundancy-aware training objective |
| `X3` | LoRA fine-tuning |
| `X4` | Coverage-aware cross-attention |
| `X5` | Segment-grounded cross-attention |
| `X4+2`, `X5+2` | X4 / X5 combined with X2 |

## Setup

```bash
python3 -m venv ~/.venvs/nlp-btl
~/.venvs/nlp-btl/bin/python -m pip install -r requirements.txt
~/.venvs/nlp-btl/bin/python -m pip install -e .
./run.sh -m src.verify_env
```

## Data

```bash
./run.sh -m src.data.fetch --dataset wikilingua
./run.sh -m src.data.fetch --dataset xlsum
./run.sh -m src.data.subsample --dataset xlsum --split validation --n 500
```

| Dataset | Source |
|---|---|
| WikiLingua-vi | [`huy-nh-2000/wikilingua`](https://huggingface.co/datasets/huy-nh-2000/wikilingua) |
| XL-Sum-vi | [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) |
| VietNews | [`nam194/vietnews`](https://huggingface.co/datasets/nam194/vietnews) |

## Checkpoints

All trained checkpoints: **https://huggingface.co/HoangQuocViet25**

They are downloaded automatically on first use. To fetch one to disk:

```bash
./run.sh scripts/pull_checkpoint.py --repo HoangQuocViet25/nlp-btl-xlsum-x2 --dest checkpoints/x2
```

## Training

```bash
./run.sh -m src.train --config configs/B@wikilingua.yaml --smoke      # 100 rows, 1 epoch
./run.sh -m src.train --config configs/B@wikilingua.yaml --device cuda
./run.sh -m src.train --config configs/X5+2.yaml --device cuda
./run.sh -m src.train --config configs/xlsum/baseline.yaml --device cuda
```

Options: `--device {cpu,mps,cuda}`, `--output DIR`, `--resume auto`, `--hub-repo USER/REPO`, `--seed N`.

## Inference and evaluation

```bash
./run.sh -m src.predict --config configs/xlsum/X2.yaml \
    --model HoangQuocViet25/nlp-btl-xlsum-x2 --tag X2@xlsum --device cuda

./run.sh -m src.baselines.extractive --config configs/S0.yaml --dataset wikilingua --split test

./run.sh -m src.eval.score --predictions predictions/X2@xlsum.jsonl \
    --dataset xlsum --split test --compare predictions/baseline@xlsum.jsonl --update
```

For `X4`, `X4+2`, `X5` and `X5+2`, pull the checkpoint to disk first and pass the local path to
`--model`; these carry extra parameters that a plain Hub load discards.

## Web demo

```bash
./run.sh -m app.server
```

Opens on http://127.0.0.1:7860. Runs all systems on the same input and shows the summaries side
by side, with compression ratio, repeated 3-gram rate and out-of-source word rate. No GPU needed.

## Kaggle

Use `notebooks/train_kaggle.ipynb`. Enable GPU, edit the first cell, run top to bottom.

## Layout

```
configs/     One YAML per system
src/         train.py, predict.py, data/, models/, eval/, baselines/, utils/
app/         FastAPI server + single-file web UI
scripts/     pull_checkpoint.py
notebooks/   Kaggle training notebook
```

## References

[ViT5](https://huggingface.co/VietAI/vit5-base)
[WikiLingua](https://huggingface.co/datasets/huy-nh-2000/wikilingua)
[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum)
