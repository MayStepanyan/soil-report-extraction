# Design: soil lab report extraction

A grower uploads a soil lab report as a PDF, digital or scanned, or as a JPEG or PNG image. The
feature proposes every
measurement as a structured, unit-normalised value with a box on the page it was read from. The
backend checks and stores these values. Lab advice (ratings, target ranges, recommendations)
comes back in its own list, never as a measurement. Reports come from any lab, country and
language.

**Where it stands.** There is a working pipeline: a CLI, an API and a review dashboard. It was
evaluated on both synthetic forms I've generated, and the real samples from the web.

1. [What the feature returns](#1-what-the-feature-returns)
2. [Pipeline](#2-pipeline)
3. [Models and methods compared](#3-models-and-methods-compared)
4. [Metrics, baseline and release thresholds](#4-metrics-baseline-and-release-thresholds)
5. [Test sets](#5-test-sets)
6. [Results](#6-results)
7. [Backend integration](#7-backend-integration)
8. [Evaluation and monitoring in production](#8-evaluation-and-monitoring-in-production)
9. [Future iterations](#9-future-iterations)

## 1. What the feature returns

![Penn State sample report with every extracted value, its label and the lab's advice boxed](img/penn_state_evidence.png)

*The required Penn State sample report as the pipeline returns it. Blue: values. Grey: their
labels. Orange: lab advice, kept out of the measurements.*

**Principles.**

- **Extract every relevant value, and flag non-confident ones for review.** The current schema contains ~50 named parameters to extract, and outputs the rest as "other". Based on the product, we can change this - e.g. some parameters like Phosphate or Magnesium might become required and flagged when missing.
- **Keep what was printed.** Label, value and unit come back as printed, next to the normalised
  ones. This will help debugging, as well as will make future mapping changes easier.
- **Every value points at the page**, with a box for the value and one for its label.

**In scope.**

- Every numeric measurement per sample. There are 51 parameter keys (`schema/fields.py`). *Core*
  keys gate a release: pH, organic matter, N, P, K, Ca, Mg, Na, CEC, EC, carbonate, texture and
  micronutrients. Anything not listed is `other`, with its printed label kept.
- Per-area values (kg/ha, lb/A), marked `calculated`.
- Unit normalisation where it is a pure change of unit (ppm to mg/kg, meq/100 g to cmol+/kg).
- Report and sample metadata, and lab advice linked to the value it is about.

**Out of scope.**

- Advice from the model outside the extracted fields
- Text a person cannot see on the page (sometimes pdfs have hidden layers, like text with covered box on top).
- Correcting phone photos: images are read as they are, with no deskew or perspective correction.

### Output schema (backend contract v1)

The backend receives a versioned export of `SoilReportProposal` (`export.py`). Every run writes it as `proposal.json`, and its JSON Schema is [`proposal.schema.json`](proposal.schema.json).

```jsonc
// Penn State sample report, abridged
{
  "schema_version": "1.0",
  "document":  { "sha256": "6aab5fc5…", "kind": "pdf", "languages": ["en"],
                 "pages": [{ "number": 1, "width": 612, "height": 792 }, …] },
  "extractor": { "pipeline_version": "0.1.0", "model": "anthropic:claude-haiku-5-5", "prompt_version": "c10", … },
  "report":    { "report_id":   { "printed": "S01-19627", "value": "S01-19627", "evidence": { "page": 1, "bbox": [0.093, 0.214, 0.157, 0.226] } },
                 "report_date": { "printed": "06/11/2014", "value": "2014-06-11", "evidence": { … } }, … },
  "samples":   [{ "id": "S01-19627", "printed": true, "plot": { "printed": "Back 40", … }, … }],
  "measurements": [{
      "id": "m9", "sample_id": "S01-19627", "parameter": "k_exchangeable",
      "printed":   { "label": "K", "value": "0.3", "unit": "meq/100g" },
      "value":     { "operator": "=", "number": 0.3, "unit": "cmol(+)/kg" },
      "canonical": null,                       // to mg/kg needs the molar mass: not a pure unit change
      "method": "Mehlich 3 (ICP)", "basis": "measured", "chemical_form": null,
      "evidence": { "page": 1, "bbox": [0.213, 0.882, 0.233, 0.896], "label_bbox": [0.215, 0.865, 0.233, 0.881], "unit_bbox": null },
      "review": { "status": "proposed", "confidence": 0.7, "reasons": [] }
  }],
  "lab_advice": [{ "id": "i4", "kind": "recommendation", "measurement_id": "m2", "text": "Phosphate (P2O5): 100 lb/A", … }],
  "warnings": [{ "code": "date_order_inferred", "message": "report date: '06/11/2014' read as 2014-06-11 (mdy order)" }]
}
```

| Block | Rules |
|---|---|
| `document` | `sha256` makes uploads idempotent; page sizes let the backend turn boxes into points. |
| `extractor` | Ties every value to the code, model and prompt that produced it. |
| boxes | `[x1, y1, x2, y2]` in 0–1, origin top-left. `label_bbox` and `unit_bbox` are optional. |
| `measurements` | `printed` is always present; `canonical` only for a pure unit change; `basis` is `measured`, `calculated` or `unknown`. |
| `review` | `proposed` or `needs_review`; `reasons` are the failed checks; `confidence` ranks values, it is not a probability. |
| `warnings` | Raised by code, with stable codes. The model's free-text notes stay in the run folder, since they can quote personal data. |

## 2. Pipeline

```mermaid
flowchart TD
    A[Upload: PDF, JPEG or PNG] --> B[Ingest: render each page, list every word with its position]
    B --> C{Page has a text layer?}
    C -- yes --> D[Words from the text layer]
    C -- no, scanned --> E[Words from OCR]
    D --> F{Classify, text rules: any soil chemistry?}
    E --> F
    F -- no --> R[Rejected]
    F -- yes or unsure --> G[Classify and segment, one model call: document types, pages, sample codes, table header]
    G -- no soil report --> R
    G -- soil report pages --> H[Read each page: values, units, labels, advice]
    H --> I[Locate each value on its page]
    I --> J[Validate and score]
    J --> K[SoilReportProposal]
```

1. **Ingest** (`ingest/`). Files are limited to 20 MB and 50 pages. A JPEG or PNG becomes a
   one-page PDF holding only the image. Digital pages use their text layer. Scanned pages are OCR'd with RapidOCR (Tesseract as fallback). Every word gets an id and a box, and the locate step cites
   these ids.
2. **Classify** (`classify/`), in two stages.
   - Text rules, free and with no model, reject files with no soil chemistry at all.
   - Everything else gets one model call over the PDF. It lists each document in the file (soil,
     plant tissue, water, manure or other) with its pages, lab, report id, sample codes and
     results table header. Files with no soil report are rejected, and pages of other documents
     are skipped.
3. **Read** (`extract/prompt.py`). One call per page, given the page image, its text and its
   document's context. It returns the printed label, value and unit, parameter key, method and
   basis for each value, plus lab advice. It gives no locations.
4. **Locate.** One call per page, given the page image, its numbered words and that page's
   values. It returns word numbers from step 1.
5. **Validate and score** (`validate/`). Create a confidence score based on checks. For example, the confidence of a predicted value is lowered when there's a mismatch between OCR's words and the model's extracted value.

**Why reading and locating are separate calls.** From my experience, a single call doing multiple jobs at once is worse than multiple, focused calls for each smaller component. My early tests confirmed this on current implementation. Also it's easier to add checks after each step, for example check if the extracted value from previous step matches the OCR value of the "Locate" step result.

**Why no self-reported confidence.** An earlier version asked the model to rate each value's
legibility. Gemini rated all 405 values "perfect", and Haiku's ratings did not follow its error
rates. Confidence now comes only from checks that code runs and names in `review.reasons`.

**Retries.**
- Rate limits, server errors and network errors are retried with backoff.
- A page is read once more when its answer failed, was cut off or did not match the schema, or
  when it lists fewer values than a fifth of the numbers the page prints. The second request says
  what was wrong, and the fuller answer is kept.
- Temperature stays at each provider's default.

In current implementation, calls run in parallel, capped at 1 + 3 per page. Every run writes a folder with the input, page images, words, prompts, raw answers and outputs. A response cache is available for re-scoring and development, and is off by default.

## 3. Models and methods compared

| Approach | Outcome |
|---|---|
| **Vision LLM, separate read and locate calls** (this pipeline) | Kept: best recall, boxes checkable in code. |
| **OCR/layout parser (PP-StructureV3), then a text-only read** | Baseline: fewer silent errors, much lower recall. |
| **Small local models, one call** (Qwen3-VL 8B, NuExtract) | Dropped: looped on dense tables, cited too many words. |

**Parser baseline** (`baselines/pp_structure`). This was run on an earlier 9-file subset, with
the same read prompt, the same checks and Haiku 5.5:

| | Parser baseline | This pipeline |
|---|---:|---:|
| F1 | 0.65 | 0.93 |
| Recall | 55 % | 92 % |
| Wrong among proposed | 2.2 % | 5.8 % |

The parser merged table rows and fused units into numbers ("33M"). Its wrong values were garbled
enough to fail the checks, while this pipeline's are clean misreads that pass them.

**Model.** Claude Haiku 5.5 on all 17 reports. Cost per page is the page's read and locate calls
plus its share of the segmentation call, at list price; time per page is its read and locate
calls.

| Model | F1 | Wrong among proposed | Core recall | Cost / page median · p95 | Time / page median · p95 |
|---|---:|---:|---:|---:|---:|
| Claude Haiku 5.5 | 0.92 | 11.1 % | 96 % | $0.004 · $0.007 | 12 s · 26 s |

| Model | Dev: wrong among proposed · core recall | Test: wrong among proposed · core recall |
|---|---:|---:|
| Claude Haiku 5.5 | 12.5 % · 96 % | 6.1 % · 93 % |

**How to choose.** This really depends on the application itself. For example, if there are too many repeated forms (same lab, same structure), a small fine-tuned local LLM/VLM (Layoutlm-style classifier or generative models like Donut with grounding + a module for linking) might be more accurate and cheaper provided a high enough load to cover the infrastructure (GPU) costs. LLM APIs are a safe initial choice for more generic, language and form-independent analysis. The ultimate decision is a balance for cost, latency and accuracy. 

**What else can work.** Aside from fine-tuned VLMs or small language models, we could also try cloud layout services (Textract, Azure Document Intelligence, Document AI) for OCR on scans, checked on language coverage, price and a box per value.

## 4. Metrics, baseline and release thresholds

**Matching.** A predicted value matches a gold value when:
- the sample, parameter and operator agree;
- the number agrees within 0.5 % in an equivalent unit.

Samples are mapped by code, and `other` is not scored. A value under a misread sample code counts
as wrong: the grower would see it under a sample that does not exist.

| Metric | Definition | Why it gates a release |
|---|---|---|
| **Wrong among proposed** | Share of proposed values that are wrong | What reaches the grower unchecked. The headline. |
| Core recall | Share of gold core values found | A report without its pH, P or K is no use for advice. |
| Review rate | Share of values sent to review | The cost of the safety net. |
| Grounding | Found values whose box overlaps gold, IoU ≥ 0.5 | The link to the page is part of the feature. |
| Metadata accuracy | Report id, report date, sample codes | Ties a report to a field and a season. |
| Advice leakage | Lab advice returned as a measurement | A recommendation stored as a value is a silent error. |
| Classification | Soil reports accepted; other documents rejected | A rejected report loses everything; an accepted invoice adds noise. |
| Cost and time per page | Median, p95, p99 | Runs on every upload, and a grower waits on it. |

Leakage is measured only where the gold annotates advice, which today is the synthetic reports.
Elsewhere a leaked recommendation counts as a wrong value instead.

Precision, recall, F1 and confidence quality (AUROC, risk–coverage) are diagnostics in
`results/results.md`. They explain a change but do not gate it.

**Baseline.** The current pipeline with Claude Haiku 5.5 (§6). The parser pipeline (§3) is the
method baseline.

**Release thresholds.** These are proposed with product and apply to a test set we'll collect with a method mentioned below. The thresholds here are placeholders and should be tuned.

| Metric | Threshold | Today (test, 2 reports) |
|---|---:|---:|
| Wrong among proposed | ≤ 2 % | 6.1 % |
| Core recall | ≥ 95 % | 93 % |
| Review rate | ≤ 30 % | 2 % |
| Grounding | ≥ 95 % | 98 % |
| Metadata accuracy | ≥ 95 % | 83 % |
| Advice leakage | 0 | not measured |
| Classification | all correct | 2/2 accepted |
| Time per page, p95 | ≤ 30 s | 26 s (all pages) |

At 2 %, a typical 25-value report has one wrong value every other report. The thresholds also
hold per slice: no language or input type may be more than 2 points worse than overall, judged
on the lower bound of a 95 % bootstrap interval over reports.

**Confidence** (`validate/scoring.py`) starts at 1.0.
- Any error sets it to 0: no box, cited words that do not spell the value, not a number, outside
  physical bounds, or a value inside advice text.
- An OCR re-read that disagrees costs 0.35.
- A repeated copy of a value is flagged but costs nothing.
- Every other warning costs 0.15.

Values at 0.7 or above are proposed and stored without flags. The weights were set by hand, and I think can be inferred from real production data in the future.

## 5. Test sets

If available, the test set will be built based on the expected production data and will contain a variety of layouts, values, languages and input types (image, scanned pdf, normal parsable pdf).

**Who does what.**
- *Product* decides what counts as an output: the parameter list, which parameters are
  required, what is lab advice and what is personal data.
- *Domain experts* (agronomists) decide the hard mappings, e.g. whether Morgan "soluble" K is
  exchangeable K, and settle disagreements between annotators.
- *Annotators* write what is printed: label, value, unit and page. A tool finds the words and
  boxes, so annotations stay short and reviewable.

**Ideal process.**
1. Collect reports, stratified by lab/layout/language/digital or scanned. Over-sample the labs our growers use more often.
2. Pre-fill each report from a pipeline run; annotators correct it value by value on the page
   image.
3. A second annotator checks each report. Disagreements go to an expert, and the decision is
   written into the annotation guideline.
4. Tag each report dev or test. Test is never used for tuning.

If there's no available real data, we could generate some examples based on small handful examples we have. For current implementation the dev set is 10 synthetic reports (EN, RU, HY; digital and scanned), 5 public lab reports (EN, ES, FR) and 2 non-soil documents. The test set is the 2 orchard reports supplied with the task. That is enough to find failure modes, but too few to decide a release.

## 6. Results

Claude Haiku 5.5, one run on 2 December 2026: 17 reports, 36 pages and 460 scored
values. Outputs and gold are in [`results/`](../results/).

Haiku accepted all 17 soil reports and rejected both other documents. During initial classification, the text rules
alone rejected the invoice; the model rejected the water analysis.

| | Reports | Wrong among proposed | Core recall | Review | Grounding | Metadata |
|---|---:|---:|---:|---:|---:|---:|
| **all** | 17 | 11.1 % | 96 % | 9 % | 95 % | 99 % |
| **dev** | 15 | 12.5 % | 96 % | 11 % | 94 % | 100 % |
| **test** | 2 | 6.1 % | 93 % | 2 % | 98 % | 83 % |
| digital | 12 | 13.2 % | 95 % | 4 % | 98 % | 98 % |
| scanned | 5 | 3.1 % | 98 % | 24 % | 85 % | 100 % |
| EN | 8 | 14.5 % | 96 % | 12 % | 97 % | 100 % |
| RU, HY | 6 | 3.4 % | 97 % | 5 % | 89 % | 100 % |
| ES, FR, IT | 3 | 15.4 % | 92 % | 6 % | 99 % | 89 % |

- **Wrong among proposed is 11.1 % overall.** About one in nine values reaching a grower
  unchecked is wrong, and few go to review. Confidence lets too much through. Two public reports,
  SCU and LARCA, account for most of it (see "Where it fails").
- **Core recall is 96 %.** The test set's 93 % is mostly four per-area trace elements on Eurofins
  page 1 that were not returned.
- **Grounding** is 98 % on digital pages and 85 % on scans, where OCR word boxes are looser.
- **Metadata**: the one miss is the AGRI report's date. It prints four dates and labels none of
  them as the report date.
- **Small slices are anecdotes.** One report moves them by tens of points.

<details><summary>Per report</summary>

| Set | Report | Language | Input | Gold values | F1 | Wrong among proposed | Recall |
|---|---|---|---|---:|---:|---:|---:|
| test | eval_agri_it | it | digital | 22 | 1.00 | 0 % | 100 % |
| test | eval_eurofins | en | digital | 77 | 0.92 | 8 % | 94 % |
| dev | continued_style_ru_blanks_pdf | ru | digital | 38 | 1.00 | 0 % | 100 % |
| dev | matrix_style_en_scan | en | scan | 44 | 1.00 | 0 % | 100 % |
| dev | matrix_style_ru_scan | ru | scan | 39 | 1.00 | 0 % | 100 % |
| dev | nl_style_ru_pdf | ru | digital | 23 | 0.89 | 12 % | 91 % |
| dev | per_sample_style_hy_pdf | hy | digital | 27 | 0.96 | 4 % | 96 % |
| dev | protocol_style_en_scan | en | scan | 14 | 0.86 | 15 % | 86 % |
| dev | protocol_style_hy_scan | hy | scan | 13 | 0.92 | 10 % | 92 % |
| dev | real_01_penn_state | en | digital | 13 | 1.00 | 0 % | 100 % |
| dev | real_02_scu_eal | en | digital | 34 | 0.71 | 44 % | 91 % |
| dev | real_03_oregon_state | en | digital | 22 | 0.92 | 15 % | 100 % |
| dev | real_04_csr_ubeda | es | digital | 27 | 0.98 | 4 % | 100 % |
| dev | real_05_larca | fr | digital | 25 | 0.69 | 39 % | 80 % |
| dev | sidebar_style_en_scan | en | scan | 17 | 1.00 | 0 % | 100 % |
| dev | sidebar_style_hy_blanks_pdf | hy | digital | 12 | 1.00 | 0 % | 100 % |
| dev | us_style_en_pdf | en | digital | 13 | 1.00 | 0 % | 100 % |

</details>

Failure modes include:
- **Mapping.** Errors here pass every check:
  - SCU's Morgan soluble cations and aqua-regia totals read as exchangeable or available, and
    total carbon as organic carbon;
  - LARCA's silt and sand fractions read as totals;
  - Eurofins "Total nitrogen stock" and "Total sulphur stock" in mg/kg, and "P-soil stock" per
    100 g, still read as per-area stocks.
- **Pages read only partly.** Eurofins page 1 lost four trace elements and LARCA page 2 its
  exchangeable cations. Both returned enough values that the retry for lazy pages did not fire.

## 7. Backend integration

```mermaid
sequenceDiagram
    participant G as Grower app
    participant B as Backend
    participant E as Extractor
    participant R as Reviewer
    G->>B: upload report
    B->>E: extract (queued, idempotent on sha256)
    E-->>B: SoilReportProposal
    B->>B: validate schema, re-check bounds and units, store
    B-->>G: proposed values shown, the rest queued for review
    R->>B: accept, correct or reject each queued value (box shown on the page)
    B->>B: log every correction
```

- **Asynchronous.** Extraction takes seconds to a minute, so the upload returns at once.
- **The backend does not trust the extractor.** It validates the JSON Schema and re-runs the
  bounds and unit checks. A value that fails is stored as `needs_review`.
- **Storage.** Printed and normalised values are stored side by side, and the proposal is kept as received for audit. 
- **Review.** Proposed values are accepted by default and stay editable. The rest wait for the
  grower or an agronomist, shown with the crop of their box. Each decision is logged as
  `(proposal id, measurement id, field, before, after, who)`.
- **Repeated values.** All are stored. In the future iterations, those can be cross-checked so they point to the same value.

## 8. Evaluation and monitoring in production

| Layer | When | Checks |
|---|---|---|
| Unit tests | Every commit | Parsing, dates, merge, grounding, retries, export |
| Gold eval on dev | Every prompt, model, check or ingest change | All metrics, per slice |
| Release gate on test | Before a release | Release thresholds, three runs |
| Shadow run | Before switching model or prompt | Candidate next to current on a sample of real uploads |
| Review labels | Continuously | A correction on a proposed value is a silent error |
| Audit | Weekly | Experts check 2 % of accepted reports |

**Regressions.** A prompt or model change triggers a regression test run, and the gate fails on a release threshold.

**Observability.** Each run already records versions, calls, tokens, cost and latency.

In production:
- **traces:** one per upload and model call;
- **metrics** by lab, language, input and model: review rate, correction rate, warning codes,
  retries, provider errors, cost and time per page;

Alerts fire when a slice leaves its weekly range. A new lab's first reports are fully reviewed.
When a provider keeps failing, a report falls back to the other provider as a whole.

**Feedback.** Corrected and audited reports go to an expert for further audit. Checked reports join the gold with
`source=production`. The test set is refreshed quarterly and then frozen; tuning uses only dev.

## 9. Future iterations

- Enhance the initial classification gate - e.g. match the uploaded file with known frequently appearing layouts instead of calling an external service or relying on keywords alone.
- Escalate the pages/values with low confidence to a stronger, more costly model
- For image upload path, add deskewing and/or other corrections. Currently for rotated images the location rectangles look weird.
- Research if we can offload part of the labs/layouts to a smaller in-house model if the cost/accuracy is better than with the LLM calls. This depends on the expected workload and the variety of reports the system will receive. This will also help with confidence since good fine-tuned models will give better per-extraction confidences compared to LLM-s self-reported ones.
- Research confidence score calculation more, I think current version is weak.
- When a provider's requests fail repeatedly, seamlessly switch to another provider.
- Check if we can have a feedback interface in frontend - i.e. the user gets results and proposes fixes, then we review them and if the fixes are valid, adjust the extractor accordingly
