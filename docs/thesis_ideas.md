# Thesis Direction Ideas

Brainstorm board for follow-on experiments after the four baselines are running.
Roughly ordered from "low-risk extension" to "novel contribution."

## 1. Bias-targeted prompting
The organizers identified three biases (chain incompleteness, proximate
preference, salience). Each bias suggests a controlled prompting
intervention you can ablate:

- *Anti-proximate prompt:* explicitly instruct the model to consider
  causes that are temporally distant from the target.
- *Salience-controlled prompt:* shuffle option order and de-emphasize the
  longest option to neutralize salience.
- *Chain-completion prompt:* ask the model to enumerate every link from
  candidate cause -> target before picking.

Compare to plain CoT. This is a cheap but publishable ablation.

## 2. Self-consistency on top of CoT
Sample N CoT generations with temperature > 0 and majority-vote the
answer letter. Measure accuracy vs. cost. The organizers' analysis of
proximate-cause preference predicts diminishing returns; quantifying that
is interesting.

## 3. Graph-based retrieval (a la AILS-NTUA)
Replace flat dense retrieval with an event-graph retriever:
- extract events from each evidence doc with an event-extraction model
- build temporal + co-reference edges
- run a graph traversal from the target event back to candidate causes
- pass the path as evidence

The 1st-place system reports 0.95 accuracy — graph retrieval is doing
real work. A small-model reproduction is a strong thesis chapter.

## 4. LoRA fine-tuning on synthetic abductive chains
Generate synthetic AER-style examples from a news/wiki corpus using a
larger teacher model, then LoRA-fine-tune a 7B student. Compare
zero-shot, RAG, CoT, and the LoRA model on the official dev set.

## 5. Calibration & abstention
The task is multiple-choice — measure the model's confidence
(token-prob of the chosen letter) and study abstention curves. AER's
distractor design makes this especially informative.

## 6. Cross-lingual generalization
If the dataset is English-only, build a small parallel-translated subset
and measure whether the model's causal reasoning survives translation.
Not always feasible, but a strong story if it is.

---

When you pick one, copy its sub-section into a new branch as
`docs/exp_<name>.md` and treat it as the experiment's design doc.
