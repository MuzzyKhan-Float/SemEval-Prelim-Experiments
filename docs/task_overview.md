# SemEval-2026 Task 12 — Task Overview

## What the task asks

**Abductive Event Reasoning (AER)** is an evidence-grounded multiple-choice
benchmark for real-world event causal inference. Each instance gives the
system:

1. A **target event** (something that happened in the world).
2. A **noisy multi-document evidence collection** (news / report excerpts).
3. A small set of **candidate causes** (option A, B, C, ...).

The system must pick the option that is the **most plausible direct cause**
of the target event. "Direct" is the key word — the gold answer is the
*proximate* trigger, not a background condition, not a downstream
consequence, and not a topically related distractor.

## Why it's hard

Per the organizers' analysis across 14 LLMs from 7 model families, three
shared inductive biases hurt performance:

1. **Causal-chain incompleteness** — models struggle to walk the full
   temporal chain from cause to effect when the chain is implicit or spans
   multiple documents.
2. **Proximate-cause preference** — somewhat counterintuitively, models
   sometimes pick the *most recent* event rather than the most causally
   relevant one. (Recency bias.)
3. **Salience bias** — the option mentioned most often or in the most
   sensational language gets picked, regardless of whether it actually
   caused the target.

These three failure modes are concrete handles for thesis-level work:
e.g. graph-aware retrieval to fight (1), counterfactual prompting to fight
(2), salience-controlled prompts and re-rankers to fight (3).

## Headline numbers (for context)

- 60 topics
- 2,831 question instances
- Best system at the time of this writing: **0.95 accuracy** (AILS-NTUA,
  graph-based retrieval + reflective prompting)

So strong open-source baselines should land somewhere in the 0.6–0.85 range
depending on model size and prompting strategy. That's the target this
scaffold lets you measure against.

## Evaluation

- Primary: **multiple-choice accuracy** on the dev split (test labels held out).
- Diagnostic breakdowns we compute automatically:
  - per-topic accuracy (60 topics)
  - accuracy by number of options
  - accuracy by total evidence length

These breakdowns matter for the thesis story — uniform numbers hide the
interesting failure modes.

## Sources
- Task page: https://sites.google.com/view/semeval2026-task12/
- Dataset:   https://github.com/sooo66/semeval2026-task12-dataset
- Codabench: https://www.codabench.org/competitions/12446/
- Task paper (arXiv 2603.21720): https://arxiv.org/abs/2603.21720
- Top system paper (AILS-NTUA, arXiv 2603.04319): https://arxiv.org/abs/2603.04319
