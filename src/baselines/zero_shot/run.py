"""Zero-shot baseline runner.

Usage:
    python -m src.baselines.zero_shot.run --config configs/zero_shot.yaml
"""

from __future__ import annotations

from src.baselines.run_common import run_baseline
from src.utils.data_loader import Example
from src.utils.prompting import load_template, render


def build_prompt(ex: Example, cfg: dict) -> str:
    template = load_template(cfg["prompt"]["template"])
    p = cfg["prompt"]
    return render(
        template, ex,
        max_total_evidence_chars=p.get("max_evidence_chars"),
        max_chars_per_doc=p.get("max_chars_per_doc", 4000),
    )


if __name__ == "__main__":
    run_baseline(build_prompt, baseline_name="zero_shot")
