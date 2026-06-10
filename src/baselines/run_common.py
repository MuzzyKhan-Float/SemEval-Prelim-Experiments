"""Shared CLI / loop logic used by every baseline runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import yaml
from tqdm import tqdm

from src.utils.data_loader import Example, load_split
from src.utils.io import write_codabench_submission, write_metrics_json, write_predictions_jsonl
from src.utils.metrics import Prediction, summarize
from src.utils.prompting import parse_answer_set


PromptBuilder = Callable[[Example, dict], str]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to a YAML config file.")
    p.add_argument("--limit", type=int, default=None, help="Override config.limit for quick tests.")
    p.add_argument("--dry-run", action="store_true", help="Render prompts but don't call the LLM.")
    return p.parse_args()


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_backend(cfg: dict):
    # Imported lazily so dry-runs don't pull torch.
    from src.utils.hf_backend import HFBackend
    m = cfg["model"]
    return HFBackend(
        model_name=m["name"],
        dtype=m.get("dtype", "auto"),
        load_in_4bit=m.get("load_in_4bit", False),
        load_in_8bit=m.get("load_in_8bit", False),
        trust_remote_code=m.get("trust_remote_code", True),
        cache_dir=m.get("cache_dir"),
    )


def build_gen(cfg: dict):
    from src.utils.hf_backend import GenerationConfig
    g = cfg.get("generation", {})
    return GenerationConfig(
        max_new_tokens=g.get("max_new_tokens", 256),
        temperature=g.get("temperature", 0.0),
        top_p=g.get("top_p", 1.0),
        do_sample=g.get("do_sample", False),
        repetition_penalty=g.get("repetition_penalty", 1.0),
    )


def run_baseline(build_prompt: PromptBuilder, baseline_name: str) -> None:
    """Execute one baseline. ``build_prompt(example, cfg) -> str``."""
    args = parse_args()
    cfg = load_config(args.config)
    if args.limit is not None:
        cfg["limit"] = args.limit

    examples = load_split(cfg["split"], cfg["data_root"], limit=cfg.get("limit"))
    print(f"[{baseline_name}] Loaded {len(examples)} examples from split={cfg['split']}")

    out_dir = Path(cfg["output_dir"]) / cfg["model"]["name"].replace("/", "__") / cfg["split"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.snapshot.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    backend = None if args.dry_run else build_backend(cfg)
    gen = None if args.dry_run else build_gen(cfg)

    preds: list[Prediction] = []
    t0 = time.time()
    for ex in tqdm(examples, desc=baseline_name):
        prompt = build_prompt(ex, cfg)
        if args.dry_run:
            raw = "Answer: A"
        else:
            raw = backend.chat([{"role": "user", "content": prompt}], gen=gen)
        pred_set = parse_answer_set(raw)
        # If the parser found nothing, fall back to "A" so we always emit a guess.
        if not pred_set:
            pred_set = {"A"}
        preds.append(Prediction(qid=ex.qid, pred_set=pred_set, gold_set=ex.answer_set, raw=raw))

    elapsed = time.time() - t0
    write_predictions_jsonl(preds, out_dir / "predictions.jsonl")
    write_codabench_submission(preds, out_dir / "submission.jsonl")

    metrics = summarize(preds, examples)
    metrics["elapsed_seconds"] = elapsed
    metrics["baseline"] = baseline_name
    metrics["model"] = cfg["model"]["name"]
    metrics["split"] = cfg["split"]
    write_metrics_json(metrics, out_dir / "metrics.json")
    score = metrics["official_score"]
    em = metrics["exact_match_rate"]
    print(f"[{baseline_name}] Done in {elapsed:.1f}s — official_score={score:.4f} exact_match={em:.4f}")
    print(f"[{baseline_name}] Wrote {out_dir}")
