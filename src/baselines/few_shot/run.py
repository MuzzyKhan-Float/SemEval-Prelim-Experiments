"""Few-shot in-context baseline runner.

Usage:
    python -m src.baselines.few_shot.run --config configs/few_shot.yaml
"""

from __future__ import annotations

import random
from functools import lru_cache

from src.baselines.run_common import run_baseline
from src.utils.data_loader import Example, load_split
from src.utils.prompting import (
    format_evidence_from_docs,
    format_options,
    load_template,
    render,
)


@lru_cache(maxsize=1)
def _sampled_demos(demo_split: str, data_root: str, n: int, seed: int) -> tuple[Example, ...]:
    pool = [e for e in load_split(demo_split, data_root) if e.answer_set]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return tuple(pool[:n])


def _format_demos(
    demos: tuple[Example, ...],
    demo_template: str,
    *,
    max_total_chars: int | None,
    max_chars_per_doc: int,
) -> str:
    blocks: list[str] = []
    for i, d in enumerate(demos, start=1):
        blocks.append(
            demo_template.format(
                idx=i,
                target_event=d.target_event.strip(),
                evidence=format_evidence_from_docs(
                    d.docs,
                    max_total_chars=max_total_chars,
                    max_chars_per_doc=max_chars_per_doc,
                ),
                options=format_options(d.options),
                answer=",".join(sorted(d.answer_set or set())),
            )
        )
    return "\n".join(blocks)


def build_prompt(ex: Example, cfg: dict) -> str:
    p = cfg["prompt"]
    template = load_template(p["template"])
    demo_template = load_template(p["demo_template"])
    demos = _sampled_demos(
        p.get("demo_split", "train"),
        cfg["data_root"],
        p.get("n_demos", 3),
        p.get("demo_seed", 42),
    )
    demos_str = _format_demos(
        demos,
        demo_template,
        max_total_chars=p.get("demo_max_evidence_chars", 1500),
        max_chars_per_doc=p.get("demo_max_chars_per_doc", 800),
    )
    return render(
        template, ex,
        extras={"n_demos": len(demos), "demos": demos_str},
        max_total_evidence_chars=p.get("max_evidence_chars"),
        max_chars_per_doc=p.get("max_chars_per_doc", 4000),
    )


if __name__ == "__main__":
    run_baseline(build_prompt, baseline_name="few_shot")
