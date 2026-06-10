# Data Analysis — SemEval-2026 Task 12

Numbers below come from `scripts/analyze_dataset.py` run on the upstream dataset
clone at `data/semeval2026-task12-dataset/`.

## Splits at a glance

| Split  | Examples | Topics | Multi-label rate | Has gold |
|--------|---------:|-------:|-----------------:|---------:|
| train  | 1,819    | 36     | 42.7%            | yes      |
| dev    | 400      | 36     | 47.5%            | yes      |
| test   | 612      | 24     | n/a              | **no** (blind) |
| sample | 200      | 10     | 41.5%            | yes      |

`reference.jsonl` at the root of the dataset folder holds the test gold (used by
the upstream eval script; we expose it via `data_loader.load_reference()`).

## Evidence is large

This is the single most important observation for baseline design.

| Stat             | train       | dev         | test        |
|------------------|------------:|------------:|------------:|
| docs / question  | mean 22.5   | mean 22.5   | mean 17.4   |
| chars / question | mean 161.8K | mean 161.1K | mean 95.9K  |
| max chars / q    | 444K        | 444K        | 148K        |

A 7B open-source model with an 8K-token window holds roughly 30K characters of
English text — i.e. about **20% of an average train/dev question's evidence**.
Truncation is unavoidable for plain zero/few-shot, which makes the **RAG
baseline mandatory**, not optional, on this task.

## Multi-label is the norm, not the exception

Almost half of train/dev questions have **>1 correct option**. Distribution of
gold-set sizes (train):

| |G| | count |
|-----|------:|
| 1   | 1,042 |
| 2   |   520 |
| 3   |   257 |

The official scoring rule rewards conservative predictions:
- exact match -> 1.0
- proper subset of the gold (no incorrect option) -> 0.5
- any incorrect option -> 0.0

So a model that always picks just one letter has a guaranteed floor of
0.5 on every multi-label instance where it picks a correct letter. That's
worth keeping in mind when comparing baselines — **don't over-predict**.

## Label balance is good

Letter-level marginal frequencies (gold set, train):

| Letter | freq |
|--------|-----:|
| A | 752 |
| B | 712 |
| C | 718 |
| D | 671 |

No strong bias toward any single letter. A "always pick A" baseline scores
roughly 0.41 (752 / 1819, ignoring partial credit) — useful as a sanity floor.

## Topic coverage

Train and dev share the same **36 topics**. Test introduces **24 new topics**
(zero-shot generalization). A few representative train topics:

- "UK holds Brexit referendum, decides to leave EU"
- "Iranian General Qasem Soleimani killed by US drone strike in Baghdad"
- "Halloween crowd crush in Seoul's Itaewon kills over 150 people"
- "OpenAI releases ChatGPT"

Topic descriptions are stored in `docs.json[*].topic`; we expose them on each
example as `Example.topic`. Per-topic accuracy is reported automatically by
`metrics.summarize`.

## Implications for baselines / thesis directions

1. **RAG is the realistic floor**, not an extension. Any baseline that
   doesn't compress / retrieve will lose information to truncation.
2. **Multi-label calibration** is a real subproblem. Token-probability
   thresholding on each letter ("predict L if p(L) > τ") is a clean lever
   to study, and its sweet spot is non-trivial because of the asymmetric
   1.0 / 0.5 / 0.0 scoring.
3. **Topic transfer**: with 24 unseen topics in the test set, anything that
   memorises train-topic specifics will fall over. This argues for
   evidence-grounded prompting over closed-book reasoning.
4. **Gold-cardinality stratification**: report scores separately for |G|=1
   vs. |G|>1. The bias-targeted prompts in `docs/thesis_ideas.md` may help
   one bucket more than the other, and that asymmetry is a publishable
   observation in itself.

## Reproducing these numbers

```powershell
.\.venv\Scripts\activate
python scripts/analyze_dataset.py --split train
python scripts/analyze_dataset.py --split dev
python scripts/analyze_dataset.py --split test
```

JSON summaries land under `results/analysis/<split>.json`.
