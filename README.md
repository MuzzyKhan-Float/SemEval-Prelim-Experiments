# SemEval-2026 Task 12 — Abductive Event Reasoning

Baseline experiments for **SemEval-2026 Task 12: Abductive Event Reasoning (AER)**, a
shared task on real-world event causal inference for large language models.

> Given a noisy multi-document evidence collection, identify the most plausible *direct*
> cause of a target event via evidence-grounded abductive inference.

- Task page: https://sites.google.com/view/semeval2026-task12/
- Dataset:   https://github.com/sooo66/semeval2026-task12-dataset
- Codabench: https://www.codabench.org/competitions/12446/

This repository is a scaffold for running and comparing several baseline approaches
(zero-shot, few-shot ICL, chain-of-thought, retrieval-augmented) against the AER
benchmark using **open-source LLMs** (Llama / Qwen / Mistral) via Hugging Face
Transformers, with the option to run on a cloud GPU (Colab / Kaggle / RunPod).

---

## Folder layout

```
SemEval Prelim Experiments/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/
│   ├── README.md
│   └── semeval2026-task12-dataset/         # cloned from upstream
│       ├── train_data/{questions.jsonl, docs.json}
│       ├── dev_data/{questions.jsonl, docs.json}
│       ├── test_data/{questions.jsonl, docs.json}      (no gold)
│       ├── sample_data/{questions.jsonl, docs.json}
│       └── reference.jsonl                              (test gold, if shipped)
├── src/
│   ├── utils/                              # data_loader, metrics, prompting, hf_backend, io
│   └── baselines/
│       ├── run_common.py                   # shared CLI / loop
│       ├── zero_shot/                      # plain prompt -> Answer: X[,Y]
│       ├── few_shot/                       # in-context demos sampled from train
│       ├── cot/                            # chain-of-thought, per-option classification
│       └── rag/                            # dense retrieval over each topic's docs
├── prompts/                                # prompt templates (.txt)
├── configs/                                # YAML per baseline (model, decoding, retrieval)
├── scripts/                                # download_dataset.sh, analyze_dataset.py
├── notebooks/                              # 01 exploration, 02 colab runner
├── results/                                # predictions, metrics, logs (gitignored)
├── docs/                                   # task_overview, data_analysis, thesis_ideas
└── tests/                                  # smoke tests (17 tests, run with pytest -q)
```

---

## Setup (Windows, venv + pip)

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy the env template and fill in any tokens you need:

```powershell
copy .env.example .env
# edit .env — at minimum set HF_TOKEN if you want gated models (Llama)
```

### Get the dataset

```powershell
cd data
git clone https://github.com/sooo66/semeval2026-task12-dataset.git
cd ..
```

Or run `scripts/download_dataset.sh` from a bash shell / WSL.

---

## Running a baseline

Each baseline is a thin runner that takes a YAML config:

```powershell
python -m src.baselines.zero_shot.run --config configs/zero_shot.yaml
python -m src.baselines.few_shot.run  --config configs/few_shot.yaml
python -m src.baselines.cot.run       --config configs/cot.yaml
python -m src.baselines.rag.run       --config configs/rag.yaml --build-index
```

Predictions land under `results/<baseline_name>/<model>/<split>/predictions.jsonl`
and metrics under `results/<baseline_name>/<model>/<split>/metrics.json`.

### Cloud GPU

Open `notebooks/02_run_baseline_colab.ipynb` in Colab/Kaggle. It clones this repo,
installs `requirements.txt`, and calls the same runners — no code duplication.

---

## Baselines included

| Baseline   | Idea                                                                                                |
|------------|-----------------------------------------------------------------------------------------------------|
| Zero-shot  | Concatenate (truncated) evidence + question + options. Ask the model for `Answer: X` or `X,Y`.       |
| Few-shot   | Same, prepended with K demonstrations sampled from the train split (multi-letter answers preserved). |
| CoT        | Reason step-by-step, classify each option (cause / background / consequence / distractor), then answer. |
| RAG        | Chunk + embed each topic's evidence, retrieve top-k for the target event, then prompt on retrieved set. |

All baselines share the same data loader, prompt-rendering helpers, and metric code,
so adding a new baseline = new folder under `src/baselines/` + new prompt + new config.

---

## Evaluation

Each question may have **one OR more** correct options (≈ 43% of train and
≈ 48% of dev are multi-label). Per the upstream README, scoring is per-instance:

- **1.0** if the predicted set equals the gold set (exact match)
- **0.5** if the predicted set is a non-empty *proper* subset of the gold (no incorrect option)
- **0.0** otherwise (any incorrect option, or empty prediction)

The overall score is the mean across instances. We also report:

- exact-match rate and partial-match rate
- per-topic score (36 topics in train/dev, 24 unseen in test)
- score by gold-set cardinality (|G| = 1 vs. > 1)
- score by evidence length bucket
- per-letter precision / recall counts

See `src/utils/metrics.py`. See `docs/data_analysis.md` for measured stats on
the actual dataset (e.g. ~160K characters of evidence per question on average,
which is why RAG is essential, not optional).

---

## Thesis directions to explore (notes)

See `docs/data_analysis.md` and `docs/task_overview.md`. Short list:

- Mitigating the three documented LLM biases for this task: *causal-chain
  incompleteness, proximate-cause preference, salience bias.*
- Graph-based evidence retrieval (event nodes, temporal edges) vs. flat dense retrieval.
- Self-consistency / reflective prompting on top of CoT.
- Small open-source model (≤8B) fine-tuned with LoRA on synthetic abductive chains.

---

## License

Code: MIT (you choose). Dataset: see the upstream repo's license.
