// Build docs/experiment_walkthrough.docx for SemEval-2026 Task 12.
// Run: node scripts/build_walkthrough_docx.js
// Requires: npm install docx (in /tmp/docxbuild or similar; we resolve via NODE_PATH).

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, LevelFormat, BorderStyle, WidthType, ShadingType,
  HeadingLevel, PageOrientation, PageBreak, ExternalHyperlink, TabStopType,
  TabStopPosition, PageNumber, Footer,
} = require("docx");

// ---------- helpers ----------
const PROJECT_ROOT = path.resolve(__dirname, "..");
const DIAGRAM_PNG = path.join(PROJECT_ROOT, "docs", "architecture.png");
const OUT_DOCX = path.join(PROJECT_ROOT, "docs", "experiment_walkthrough.docx");

const C = {
  primary: "1E3A8A",  // deep blue
  accent: "0E7490",   // teal
  muted: "475569",
  rule: "94A3B8",
  cellHeader: "E0E7FF",
  cellAlt: "F8FAFC",
};

const FONT = "Calibri";

function p(text, opts = {}) {
  const { bold = false, italic = false, size, color, align } = opts;
  return new Paragraph({
    alignment: align,
    children: [new TextRun({ text, bold, italics: italic, size, color, font: FONT })],
    spacing: { after: 120, line: 300 },
  });
}

function pruns(runs, opts = {}) {
  return new Paragraph({
    alignment: opts.align,
    children: runs,
    spacing: { after: 120, line: 300 },
  });
}

function r(text, opts = {}) {
  return new TextRun({ text, font: FONT, ...opts });
}

function code(text) {
  return new TextRun({ text, font: "Consolas", color: "0F172A" });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, bold: true, size: 36, color: C.primary, font: FONT })],
    spacing: { before: 360, after: 200 },
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({ text, bold: true, size: 28, color: C.primary, font: FONT })],
    spacing: { before: 280, after: 140 },
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    children: [new TextRun({ text, bold: true, size: 24, color: C.accent, font: FONT })],
    spacing: { before: 200, after: 100 },
  });
}

function bullet(text, level = 0) {
  return new Paragraph({
    numbering: { reference: "bullets", level },
    children: [new TextRun({ text, font: FONT, size: 22 })],
    spacing: { after: 80, line: 280 },
  });
}

function bulletRuns(runs, level = 0) {
  return new Paragraph({
    numbering: { reference: "bullets", level },
    children: runs,
    spacing: { after: 80, line: 280 },
  });
}

function numbered(text, ref = "numbered") {
  return new Paragraph({
    numbering: { reference: ref, level: 0 },
    children: [new TextRun({ text, font: FONT, size: 22 })],
    spacing: { after: 80, line: 280 },
  });
}

function rule() {
  return new Paragraph({
    border: {
      bottom: { style: BorderStyle.SINGLE, size: 6, color: C.rule, space: 1 },
    },
    spacing: { before: 80, after: 160 },
  });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

// Two-column key/value table for "facts at a glance"
function kvTable(rows, leftPct = 0.32) {
  const total = 9360;
  const left = Math.round(total * leftPct);
  const right = total - left;
  const cellMargins = { top: 80, bottom: 80, left: 120, right: 120 };
  const border = { style: BorderStyle.SINGLE, size: 4, color: C.rule };
  const borders = { top: border, bottom: border, left: border, right: border };
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: [left, right],
    rows: rows.map(([k, v], i) => new TableRow({
      children: [
        new TableCell({
          borders,
          width: { size: left, type: WidthType.DXA },
          shading: { fill: i % 2 === 0 ? C.cellHeader : C.cellAlt, type: ShadingType.CLEAR, color: "auto" },
          margins: cellMargins,
          children: [new Paragraph({ children: [new TextRun({ text: k, bold: true, font: FONT, size: 22 })] })],
        }),
        new TableCell({
          borders,
          width: { size: right, type: WidthType.DXA },
          shading: { fill: "FFFFFF", type: ShadingType.CLEAR, color: "auto" },
          margins: cellMargins,
          children: [new Paragraph({ children: [new TextRun({ text: v, font: FONT, size: 22 })] })],
        }),
      ],
    })),
  });
}

function dataHeaderTable(header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cellMargins = { top: 80, bottom: 80, left: 120, right: 120 };
  const border = { style: BorderStyle.SINGLE, size: 4, color: C.rule };
  const borders = { top: border, bottom: border, left: border, right: border };
  const headerRow = new TableRow({
    tableHeader: true,
    children: header.map((h, i) => new TableCell({
      borders,
      width: { size: widths[i], type: WidthType.DXA },
      shading: { fill: C.cellHeader, type: ShadingType.CLEAR, color: "auto" },
      margins: cellMargins,
      children: [new Paragraph({ children: [new TextRun({ text: h, bold: true, font: FONT, size: 22 })] })],
    })),
  });
  const bodyRows = rows.map((row, ri) => new TableRow({
    children: row.map((cell, ci) => new TableCell({
      borders,
      width: { size: widths[ci], type: WidthType.DXA },
      shading: { fill: ri % 2 === 0 ? "FFFFFF" : C.cellAlt, type: ShadingType.CLEAR, color: "auto" },
      margins: cellMargins,
      children: [new Paragraph({ children: [new TextRun({ text: String(cell), font: FONT, size: 22 })] })],
    })),
  }));
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [headerRow, ...bodyRows],
  });
}

// ---------- document content ----------

function titleBlock() {
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 1200, after: 200 },
      children: [new TextRun({
        text: "SemEval-2026 Task 12",
        bold: true, size: 56, color: C.primary, font: FONT,
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 200 },
      children: [new TextRun({
        text: "Abductive Event Reasoning — Baseline Experiment Walkthrough",
        bold: true, size: 36, color: C.accent, font: FONT,
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 800 },
      children: [new TextRun({
        text: "Methodology, system architecture, and per-baseline pipeline",
        italics: true, size: 24, color: C.muted, font: FONT,
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 120 },
      children: [new TextRun({ text: "Author: Muzzy", size: 22, font: FONT })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 120 },
      children: [new TextRun({ text: "MS Thesis preliminary experiments", size: 22, font: FONT })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 120 },
      children: [new TextRun({ text: "May 2026", size: 22, font: FONT })],
    }),
    pageBreak(),
  ];
}

function section1_background() {
  return [
    h1("1. Task Background"),
    p(
      "SemEval-2026 Task 12, Abductive Event Reasoning (AER), is an evidence-grounded multiple-choice benchmark for real-world event causal inference with large language models. Each instance presents a target event together with a noisy multi-document evidence collection and a set of candidate explanations; the system must identify every option that is a plausible direct cause of the target event."
    ),
    p(
      "The task organisers explicitly distinguish a direct cause — the proximate trigger that most immediately enables the target — from three commonly confused categories: background conditions, downstream consequences, and topically related but causally unrelated facts. Across an evaluation of fourteen contemporary LLMs spanning seven model families, the organisers documented three shared inductive biases that depress performance on AER: causal-chain incompleteness, proximate-cause preference, and salience bias. These three failure modes are the principal motivation for the baseline portfolio described in this document."
    ),
    h3("1.1 Why this matters for the present thesis"),
    p(
      "AER offers a relatively clean experimental surface on which to study how prompting strategies, retrieval, and small-scale supervised adaptation interact to mitigate well-characterised reasoning biases in open-source LLMs. The four baselines in this scaffold establish a reproducible floor against which subsequent thesis interventions (bias-targeted prompting, self-consistency, graph-based retrieval, LoRA fine-tuning) can be compared on equal footing."
    ),
    h3("1.2 References"),
    bullet("Task page: https://sites.google.com/view/semeval2026-task12/"),
    bullet("Dataset: https://github.com/sooo66/semeval2026-task12-dataset"),
    bullet("Codabench: https://www.codabench.org/competitions/12446/"),
    bullet("Task paper (arXiv 2603.21720)"),
    bullet("Best system to date — AILS-NTUA, accuracy 0.95 (arXiv 2603.04319)"),
  ];
}

function section2_dataset() {
  return [
    h1("2. Dataset"),
    p(
      "The dataset, distributed at github.com/sooo66/semeval2026-task12-dataset, consists of four splits: train, dev, test (blind), and a small sample for smoke-testing. Each split contains two files: questions.jsonl with one multiple-choice instance per line, and docs.json with the supporting documents grouped by topic_id. A separate reference.jsonl ships the held-out test answers for offline evaluation."
    ),
    h3("2.1 Splits at a glance"),
    dataHeaderTable(
      ["Split", "Examples", "Topics", "Multi-label", "Has gold"],
      [
        ["train",  "1,819", "36", "42.7%", "yes"],
        ["dev",    "400",   "36", "47.5%", "yes"],
        ["test",   "612",   "24", "n/a",   "no (blind)"],
        ["sample", "200",   "10", "41.5%", "yes"],
      ],
      [1860, 1700, 1700, 2200, 1900],
    ),
    p(""),
    h3("2.2 Three properties that drive every design decision"),
    pruns([
      r("Evidence is large. ", { bold: true }),
      r(
        "Mean evidence per question is approximately 162,000 characters in train and dev (median ~134K, max ~445K). A 7-billion-parameter open-source model with an 8K-token context window holds roughly 30,000 characters of English text, i.e. about twenty per cent of an average instance. Truncation is therefore unavoidable for any baseline that does not retrieve, which is precisely why retrieval-augmented generation (RAG) is included as a primary baseline rather than an extension."
      ),
    ]),
    pruns([
      r("Multi-label is the norm. ", { bold: true }),
      r(
        "Approximately 43–48% of train and dev instances have more than one correct option. The official scoring scheme, summarised in Section 6, rewards conservative predictions: any incorrect option in the predicted set collapses the score to zero, whereas a correct proper subset of the gold receives partial credit (0.5)."
      ),
    ]),
    pruns([
      r("Topic transfer matters. ", { bold: true }),
      r(
        "Train and dev share the same 36 topics; the test split introduces 24 unseen topics. Closed-book reasoning that memorises train-topic specifics will not generalise. This argues for evidence-grounded prompting and per-topic accuracy reporting, both of which the scaffold implements."
      ),
    ]),
    h3("2.3 Record schema (verbatim from upstream)"),
    new Paragraph({
      shading: { fill: C.cellAlt, type: ShadingType.CLEAR, color: "auto" },
      children: [code(
        '{ "topic_id": 11, "id": "q-101", "target_event": "...",\n' +
        '  "option_A": "...", "option_B": "...", "option_C": "...", "option_D": "...",\n' +
        '  "golden_answer": "A,B" }'
      )],
      spacing: { after: 160 },
    }),
    p(
      "The loader described in Section 4.2 normalises this representation into a typed Example dataclass and joins each question with its topic's documents; the rest of the system depends only on the loader's output."
    ),
  ];
}

function section3_architecture() {
  // Embed the diagram image. We keep it on its own page for legibility.
  const imgBuf = fs.readFileSync(DIAGRAM_PNG);
  return [
    h1("3. System Architecture"),
    p(
      "The scaffold separates concerns along seven discrete stages: (1) dataset, (2) loader and normalisation, (3) prompt construction with four parallel baselines, (4) LLM inference via a shared HuggingFace backend, (5) answer parsing, (6) scoring under the official partial-match metric, and (7) output serialisation. Each baseline differs only in its prompt-construction stage; every other component is shared, which keeps the comparison between baselines clean."
    ),
    p(
      "Figure 1 depicts the complete pipeline. Each stage is annotated with the exact source-file path it lives in. Configuration files (configs/) and prompt templates (prompts/) are external inputs that bind to the system at run time, shown as dashed connections from the side panels. Section 4 walks through every stage in order, with explicit pointers to the files that implement it."
    ),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      keepLines: true,
      children: [new ImageRun({
        type: "png",
        data: imgBuf,
        // ~5.7" x 7.45" so it fits comfortably on a single US-Letter page with caption
        transformation: { width: 410, height: 535 },
        altText: {
          title: "Figure 1: Baseline system architecture",
          description: "Top-down architecture diagram showing dataset, loader, four parallel baselines, LLM, parser, metrics, and outputs.",
          name: "architecture-diagram",
        },
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 80, after: 80 },
      children: [new TextRun({
        text: "Figure 1. Baseline system architecture (data flow top-to-bottom). Source: docs/architecture.svg.",
        italics: true, size: 20, color: C.muted, font: FONT,
      })],
    }),
    pageBreak(),
  ];
}

function section4_walkthrough() {
  return [
    h1("4. Step-by-step pipeline walkthrough"),
    p(
      "This section walks through the seven stages of Figure 1 in order. Each subsection identifies the source files involved, the data that flows in and out, and the design decisions worth defending."
    ),

    // ---------------- Step 1 ----------------
    h2("4.1 Step 1 — Dataset on disk"),
    p(
      "The upstream dataset is cloned verbatim into data/semeval2026-task12-dataset/. The folder layout mirrors the upstream repository, with one directory per split (train_data/, dev_data/, test_data/, sample_data/) plus a top-level reference.jsonl that ships the held-out test gold for offline evaluation."
    ),
    bulletRuns([code("data/semeval2026-task12-dataset/<split>_data/questions.jsonl"),
                r(" — one JSON record per line, fields documented in §2.3.")]),
    bulletRuns([code("data/semeval2026-task12-dataset/<split>_data/docs.json"),
                r(" — list of topic objects, each with a docs[] array of retrieved articles.")]),
    bulletRuns([code("data/semeval2026-task12-dataset/reference.jsonl"),
                r(" — qid → answer map for the blind test split, consumed via "),
                code("data_loader.load_reference()"),
                r(".")]),
    p("This stage corresponds to the topmost row in Figure 1."),

    // ---------------- Step 2 ----------------
    h2("4.2 Step 2 — Loading and normalisation"),
    p(
      "The loader translates the on-disk schema into a single typed dataclass that the rest of the system consumes. Decoupling the rest of the codebase from the upstream JSON layout means that any future change to that layout requires editing exactly one file."
    ),
    bulletRuns([r("File: "), code("src/utils/data_loader.py")]),
    bulletRuns([r("Entry point: "), code("load_split(split, data_root, limit=None) → list[Example]")]),
    bulletRuns([r("Normalised record: "), code("Example{ qid, topic_id, topic, target_event, options{A..D}, answer_set, docs[] }")]),
    p("Two normalisation choices are worth flagging:"),
    numbered("The golden_answer string ('A', or 'A,B', etc.) is parsed into a set so downstream multi-label scoring can be implemented without further string manipulation."),
    numbered("Each question is joined with its topic's documents at load time; the resulting Example is self-contained, which simplifies parallelism, caching, and testing."),

    // ---------------- Step 3 ----------------
    h2("4.3 Step 3 — Prompt construction (four parallel baselines)"),
    p(
      "Each baseline's runner contributes one function: build_prompt(example, cfg) → str. The function reads the relevant prompt template from prompts/ and substitutes the placeholders. Templates and runners are intentionally minimal so that the textual structure of each baseline is fully visible in version control."
    ),
    h3("4.3.1 Shared rendering helpers"),
    bulletRuns([r("File: "), code("src/utils/prompting.py")]),
    bulletRuns([r("Functions: "), code("load_template(name)"), r(", "), code("render(template, example, ...)"),
                r(", "), code("format_options(options)"), r(", "),
                code("format_evidence_from_docs(docs, max_total_chars, max_chars_per_doc)"), r(".")]),
    bulletRuns([r("Truncation policy: every renderer enforces a per-document character cap and a per-prompt total cap, both configurable in YAML so they track the chosen model's context window.")]),

    h3("4.3.2 Zero-shot baseline"),
    bulletRuns([r("Files: "), code("src/baselines/zero_shot/run.py"), r(", "), code("prompts/zero_shot.txt"), r(", "), code("configs/zero_shot.yaml"), r(".")]),
    p("The zero-shot baseline concatenates the target event, a per-question budget of evidence (default 12,000 characters total, 4,000 per document), and the four options. The model is asked to emit a single line of the form 'Answer: X' or 'Answer: X,Y'. Greedy decoding (T = 0) and a small max_new_tokens (16) make this baseline cheap to run and serve as a meaningful floor for comparison."),

    h3("4.3.3 Few-shot in-context learning baseline"),
    bulletRuns([r("Files: "), code("src/baselines/few_shot/run.py"), r(", "), code("prompts/few_shot.txt"), r(" + "), code("prompts/few_shot_demo.txt"), r(", "), code("configs/few_shot.yaml"), r(".")]),
    p("Three demonstrations are sampled from the train split with a fixed seed (42 by default). The demonstrations are rendered using the same letter format as the target prompt (including comma-separated multi-letter answers, which preserves the multi-label distribution the model will encounter at test time). A separate, smaller character budget applies to demonstration evidence (1,500 total, 800 per document) so that the worked examples remain compact."),

    h3("4.3.4 Chain-of-thought baseline"),
    bulletRuns([r("Files: "), code("src/baselines/cot/run.py"), r(", "), code("prompts/cot.txt"), r(", "), code("configs/cot.yaml"), r(".")]),
    p("The chain-of-thought baseline gives the model an explicit three-step reasoning recipe: restate the target event, classify each option as direct cause / background / consequence / distractor with citation back to evidence documents, and only then emit the final 'Answer:' line. This recipe is a deliberate response to the three documented LLM biases for AER: forcing the model to enumerate causal chains and to label background/consequence options reduces both proximate-cause preference and salience bias on inspection of intermediate reasoning."),
    p("Generation budget is raised to 768 tokens to accommodate the reasoning trace; the parser pulls only the final 'Answer:' line."),

    h3("4.3.5 Retrieval-augmented (RAG) baseline"),
    bulletRuns([r("Files: "), code("src/baselines/rag/run.py"), r(" + "), code("src/baselines/rag/retriever.py"), r(", "), code("prompts/rag.txt"), r(", "), code("configs/rag.yaml"), r(".")]),
    p("For each question, the topic's documents are chunked into 600-character pieces with 100-character overlap, encoded with the sentence-transformers all-MiniLM-L6-v2 encoder, and ranked against a query derived from the target event ('What directly caused: <target_event>'). The top-five chunks are concatenated, citation-tagged with their source document index, and substituted into prompts/rag.txt. Because the average instance contains roughly 162K characters of evidence — about five times what a 7B/8K model can hold — RAG is the only baseline that does not rely on aggressive truncation."),

    // ---------------- Step 4 ----------------
    h2("4.4 Step 4 — LLM inference"),
    p(
      "All four baselines call the same backend, which abstracts model loading, chat-template application, tokenisation, and generation behind a single function."
    ),
    bulletRuns([r("File: "), code("src/utils/hf_backend.py")]),
    bulletRuns([r("Entry point: "), code("HFBackend(model_name).chat(messages, GenerationConfig)")]),
    bulletRuns([r("Default model: "), code("Qwen/Qwen2.5-7B-Instruct"), r(" loaded in 4-bit via bitsandbytes; configurable to any HuggingFace causal-LM checkpoint (e.g. Llama-3, Mistral-7B-Instruct).")]),
    bulletRuns([r("Decoding: greedy (T = 0) by default to make the comparison deterministic; configs expose temperature, top_p, sampling, and repetition_penalty for sensitivity studies.")]),
    bulletRuns([r("Device map: "), code('"auto"'), r(" so the same code runs unchanged on a free-tier Colab T4, a Kaggle P100, or a RunPod A100.")]),

    // ---------------- Step 5 ----------------
    h2("4.5 Step 5 — Answer parsing"),
    p(
      "Robust parsing matters more than the prompt template suggests, because instruction-tuned models occasionally append unsolicited commentary or repeat option text. The parser prefers the last 'Answer:' line in the model's output, scanning that line for any A–D letter and returning the resulting set. If no such line is present, it falls back to scanning the whole output; if no letters are found at all, it falls back to predicting {A} so that every instance produces a parseable submission."
    ),
    bulletRuns([r("File: "), code("src/utils/prompting.py"), r(" — "), code("parse_answer_set(text) → set[str]"), r(".")]),
    bulletRuns([r("Tested in "), code("tests/test_smoke.py"), r(" against single-letter, multi-letter, with-reasoning, and adversarial inputs.")]),

    // ---------------- Step 6 ----------------
    h2("4.6 Step 6 — Scoring"),
    p(
      "Scoring follows the official scheme published in the upstream README. Per instance:"
    ),
    bulletRuns([r("1.0 — exact match: the predicted set equals the gold set.")]),
    bulletRuns([r("0.5 — partial match: the predicted set is a non-empty proper subset of the gold and contains no incorrect option.")]),
    bulletRuns([r("0.0 — otherwise (any incorrect letter in the prediction, or an empty prediction).")]),
    p(
      "The overall score is the mean across instances. The scaffold additionally reports five diagnostic breakdowns — exact-match rate, partial-match rate, per-topic score (36 topics in train/dev, 24 unseen in test), score by gold-set cardinality (|G| = 1 versus |G| > 1), and score by evidence-length bucket — which together support the per-bias analyses described in docs/thesis_ideas.md."
    ),
    bulletRuns([r("File: "), code("src/utils/metrics.py"), r(" — "), code("instance_score()"), r(", "), code("summarize()"), r(".")]),

    // ---------------- Step 7 ----------------
    h2("4.7 Step 7 — Outputs"),
    p(
      "Every run lands under results/<baseline>/<model_name>/<split>/, named after the configuration that produced it so multiple model/split combinations coexist without collision."
    ),
    bulletRuns([code("predictions.jsonl"), r(" — one record per question, capturing predicted set, gold set, and the model's raw output (for error analysis).")]),
    bulletRuns([code("submission.jsonl"), r(" — Codabench-friendly { id, answer: \"A,B\" } format.")]),
    bulletRuns([code("metrics.json"), r(" — full diagnostic block returned by "), code("summarize()"),
                r(", augmented with elapsed time, baseline name, model name, and split.")]),
    bulletRuns([code("config.snapshot.json"), r(" — verbatim copy of the YAML configuration used, so any reported number is exactly reproducible.")]),
    bulletRuns([r("Helpers: "), code("src/utils/io.py"), r(" — "), code("write_predictions_jsonl()"), r(", "),
                code("write_codabench_submission()"), r(", "), code("write_metrics_json()"), r(".")]),
  ];
}

function section5_perBaseline() {
  return [
    h1("5. Per-baseline summary"),
    p(
      "The four baselines vary along two axes: how much context reaches the model (truncation versus retrieval) and how much reasoning the model is asked to perform (none, by example, or by explicit recipe). Table 1 collects their distinguishing knobs in one place."
    ),
    dataHeaderTable(
      ["Baseline", "Context strategy", "Reasoning prompt", "Generation budget", "Default config"],
      [
        ["Zero-shot", "Truncate evidence to 12K chars total", "None — direct answer", "16 tokens", "configs/zero_shot.yaml"],
        ["Few-shot",  "Truncate; prepend 3 train demos", "Demonstration only", "16 tokens", "configs/few_shot.yaml"],
        ["CoT",       "Truncate evidence to 10K chars total", "Three-step recipe with bias-aware classification", "768 tokens", "configs/cot.yaml"],
        ["RAG",       "Top-5 chunks (600 chars, k=5) via MiniLM-L6-v2", "Direct answer over retrieved chunks", "16 tokens", "configs/rag.yaml"],
      ],
      [1500, 2400, 2860, 1300, 1300],
    ),
    p(""),
    p(
      "Table 1. Distinguishing knobs across the four baselines. All four share the data loader (Step 2), the LLM backend (Step 4), the answer parser (Step 5), the scoring (Step 6), and the output writers (Step 7). The only intentional differences are the context strategy and the reasoning prompt."
    ),
  ];
}

function section6_evaluation() {
  return [
    h1("6. Evaluation methodology"),
    p(
      "The primary metric is the official partial-match score described in §4.6, computed on the dev split. The same script also writes a Codabench-formatted submission for the test split, where the gold labels are withheld upstream; offline scoring of that submission against reference.jsonl is supported via load_reference()."
    ),
    h3("6.1 Why diagnostic breakdowns matter"),
    p(
      "A single aggregate number obscures the bias-specific failure modes the AER organisers documented. In particular, the |G|=1 vs. |G|>1 breakdown isolates calibration errors (how many letters the model predicts) from causal errors (which letters), and the per-topic breakdown reveals whether the model is overfitting to one of the 36 visible topics — a critical question because the test split introduces 24 entirely new topics."
    ),
    h3("6.2 Sanity floors"),
    p(
      "Two trivial baselines are useful as floors. First, 'always pick A' scores roughly 0.41 on train under the official metric (752 of 1,819 questions have an 'A' in the gold set; partial credit lifts the rest). Second, the dry-run mode (--dry-run) emits 'Answer: A' for every question without invoking the LLM, which is also useful as an end-to-end smoke test of the data loader, prompt rendering, parsing, and scoring code paths."
    ),
  ];
}

function section7_repro() {
  return [
    h1("7. Reproducibility"),
    p(
      "The scaffold is intentionally lean. All experimental knobs live in YAML configurations under configs/; the runners themselves are thin glue. A complete experiment is reproducible from three artefacts: the configuration file, the dataset clone (pinned by the upstream commit), and the requirements.txt lockfile."
    ),
    h3("7.1 Local setup (Windows / venv)"),
    new Paragraph({
      shading: { fill: C.cellAlt, type: ShadingType.CLEAR, color: "auto" },
      spacing: { after: 160 },
      children: [code(
        "python -m venv .venv\n" +
        ".\\.venv\\Scripts\\activate\n" +
        "pip install -r requirements.txt\n" +
        "bash scripts/download_dataset.sh"
      )],
    }),
    h3("7.2 Smoke test"),
    new Paragraph({
      shading: { fill: C.cellAlt, type: ShadingType.CLEAR, color: "auto" },
      spacing: { after: 160 },
      children: [code(
        "pytest -q tests/                                         # 17 tests, no GPU required\n" +
        "python scripts/analyze_dataset.py --split dev            # writes results/analysis/dev.json\n" +
        "python -m src.baselines.zero_shot.run --config configs/zero_shot.yaml --limit 5 --dry-run"
      )],
    }),
    h3("7.3 Full baseline run on a cloud GPU"),
    p(
      "The notebook notebooks/02_run_baseline_colab.ipynb installs requirements.txt, downloads the dataset, and invokes the same runners listed above. No code is duplicated between the local Windows workflow and the Colab/Kaggle workflow."
    ),
  ];
}

function section8_appendix() {
  return [
    h1("Appendix A — File index"),
    dataHeaderTable(
      ["Path", "Role"],
      [
        ["data/semeval2026-task12-dataset/", "Cloned dataset (gitignored)"],
        ["src/utils/data_loader.py",         "Dataset loader, Example dataclass, reference loader"],
        ["src/utils/prompting.py",           "Template loading, evidence/option formatting, answer parser"],
        ["src/utils/hf_backend.py",          "HuggingFace chat-style generation wrapper"],
        ["src/utils/metrics.py",             "Official partial-match scoring + diagnostic breakdowns"],
        ["src/utils/io.py",                  "Predictions / submission / metrics writers"],
        ["src/baselines/run_common.py",      "Shared CLI, config loading, run loop"],
        ["src/baselines/zero_shot/run.py",   "Zero-shot runner (build_prompt only)"],
        ["src/baselines/few_shot/run.py",    "Few-shot runner (demo sampler + build_prompt)"],
        ["src/baselines/cot/run.py",         "Chain-of-thought runner"],
        ["src/baselines/rag/run.py",         "RAG runner"],
        ["src/baselines/rag/retriever.py",   "Chunker + dense retriever"],
        ["prompts/*.txt",                    "Prompt templates (one per baseline + few_shot_demo)"],
        ["configs/*.yaml",                   "Per-baseline configurations"],
        ["scripts/download_dataset.sh",      "Clone the upstream dataset"],
        ["scripts/analyze_dataset.py",       "Per-split exploratory analysis"],
        ["notebooks/01_dataset_exploration.ipynb", "Local exploratory notebook"],
        ["notebooks/02_run_baseline_colab.ipynb",  "Colab/Kaggle runner notebook"],
        ["tests/",                           "pytest smoke tests (17 tests, no GPU)"],
        ["docs/task_overview.md",            "Short task-background note"],
        ["docs/data_analysis.md",            "Measured dataset statistics"],
        ["docs/thesis_ideas.md",             "Six thesis-direction sketches"],
        ["docs/architecture.svg",            "Source for Figure 1 (vector)"],
        ["docs/architecture.mmd",            "Mermaid mirror of Figure 1 (editable)"],
        ["docs/architecture.png",            "Rasterised Figure 1 used in this document"],
        ["docs/experiment_walkthrough.docx", "This document"],
      ],
      [3500, 5860],
    ),
  ];
}

// ---------- assemble ----------
const children = [
  ...titleBlock(),
  ...section1_background(),
  ...section2_dataset(),
  ...section3_architecture(),
  ...section4_walkthrough(),
  ...section5_perBaseline(),
  ...section6_evaluation(),
  ...section7_repro(),
  ...section8_appendix(),
];

const doc = new Document({
  creator: "Muzzy",
  title: "SemEval-2026 Task 12 — Baseline Experiment Walkthrough",
  description: "Methodology, system architecture, and per-baseline pipeline for the AER baselines.",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: FONT, color: C.primary },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: FONT, color: C.primary },
        paragraph: { spacing: { before: 280, after: 140 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: FONT, color: C.accent },
        paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [
          { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
        ] },
      { reference: "numbered",
        levels: [
          { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
        ] },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "SemEval-2026 Task 12 — Baseline Experiment Walkthrough · Page ", size: 18, color: C.muted, font: FONT }),
            new TextRun({ children: [PageNumber.CURRENT], size: 18, color: C.muted, font: FONT }),
            new TextRun({ text: " of ", size: 18, color: C.muted, font: FONT }),
            new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18, color: C.muted, font: FONT }),
          ],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT_DOCX, buf);
  console.log("Wrote", OUT_DOCX, "(" + buf.length + " bytes)");
});
