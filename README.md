# soil-report-extraction

[![CI](https://github.com/MayStepanyan/soil-report-extraction/actions/workflows/ci.yml/badge.svg)](https://github.com/MayStepanyan/soil-report-extraction/actions/workflows/ci.yml)

Extracts measurements from soil lab reports (PDF, digital or scanned, or a JPEG or PNG image)
into a fixed, unit-normalised schema. Every value points back to the words it was read from, so
it can be checked on the page.

| | |
|---|---|
| Design: pipeline, models, test set, metrics, thresholds, backend, monitoring | [`docs/design.md`](docs/design.md) |
| Backend contract (JSON Schema of `proposal.json`) | [`docs/proposal.schema.json`](docs/proposal.schema.json) |
| Outputs, scores and the gold they were checked against | [`results/`](results/) |
| Reports used, with links | [`parsed_examples/SOURCES.md`](parsed_examples/SOURCES.md) |
| AI tools and workflow | [`docs/ai-tools.md`](docs/ai-tools.md) |

## Results

Claude Haiku 5.5 on 17 reports. The dev set is 10 synthetic and 5 public lab reports. The test
set is 2 private orchard reports, not in the repo. That is enough to find failure modes, not to
decide a release ([design §6](docs/design.md#6-results)).

| | Reports | Wrong among proposed | Core recall | Boxed correctly |
|---|---:|---:|---:|---:|
| dev | 15 | 12.5 % | 96 % | 94 % |
| test | 2 | 6.1 % | 93 % | 98 % |

Per page: $0.004 median and $0.007 at p95; the read and locate calls take 12 s median and 26 s
at p95.

Known limits:
- Overall, 11.1 % of the values proposed without review are wrong, against a target of 2 %
  ([design §4](docs/design.md#4-metrics-baseline-and-release-thresholds)). Most of it is mapping
  errors on two public reports, which pass every check.
- Confidence barely separates right from wrong values (AUROC 0.60). The check weights are set by
  hand.
- The gold for the 5 public reports was made by Claude Opus 5.5 and not reviewed by hand, so their
  scores are approximate. The synthetic reports have exact gold.

## Install

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras
echo 'ANTHROPIC_API_KEY=...' >> .env    # or GEMINI_API_KEY for gemini:* models

# scanned pages need OCR: RapidOCR is installed by the extra, Tesseract re-reads each value
sudo apt install tesseract-ocr tesseract-ocr-ita tesseract-ocr-rus tesseract-ocr-hye
```

Extras: `anthropic` (loads `.env`), `gemini`, `ocr`, `serve` (API and dashboard), `dev`.

## Extract

```bash
uv run soil-report-extraction extract report.pdf                  # anthropic:claude-haiku-5-5
uv run soil-report-extraction extract report.pdf --model gemini:gemini-3.1-flash-lite
uv run soil-report-extraction extract report.pdf --dry-run        # prompts only, no call
```

Each run writes a folder in `runs/` with `proposal.json` (what the backend receives),
`extraction.json` (the full output with every check) and everything needed to debug it: page
images, word index, prompts and raw answers. Every call is live unless `--cache` is passed; then
identical requests are answered from `.llm_cache/`, as the dashboard's "use cache" box does.
Live calls are capped at 1 + 3 per page (`--max-calls`). `--no-ocr` and `--no-reread` turn off OCR of
scanned pages and the Tesseract re-read of values.

## Dashboard

```bash
uv run soil-report-extraction serve [--gold-dir data/val/gold --gold-dir data/real/gold]
```

Open http://127.0.0.1:8000/ and upload a PDF, JPEG or PNG; each upload can pick its model.
- **Report:** every value and label boxed on the page and coloured by status, with the values
  table and their checks. Clicking a value zooms into its box. Lab advice and warnings are
  hidden until asked for.
- **Eval:** wrong and missed values against the gold (needs `--gold-dir`).
- **Debug:** prompts, raw answers and drafts.

The sidebar totals the list-price cost of live calls per model.

![Report view: the Penn State sample report, a value zoomed on its page](docs/img/dashboard_report.jpg)

![Eval view: a synthetic Russian report, where the clay row "Ил" was read as silt](docs/img/dashboard_eval.jpg)

Docker image with OCR, keeping runs and the cache in `/data`:

```bash
docker build -t soil-report-extraction .
docker run --rm -p 8000:8000 -v "$PWD/data-docker:/data" --env-file .env soil-report-extraction
```

## Evaluate

```bash
uv run soil-report-extraction extract parsed_examples/*.pdf data/val/pdfs/*.pdf --runs-dir runs/final
uv run soil-report-extraction eval --runs-dir runs/final \
    --gold-dir data/val/gold --gold-dir data/real/gold --out results.md
```

Runs are matched to gold by the sha256 of the input file. `eval` prints every metric per model
and slice, how well confidence separates right from wrong values, and which documents were
rejected.

- **`data/val/`**: synthetic PDFs with exact gold. Scans were made with `scripts/make_scan.py`;
  `scripts/blank_values.py` blanked some cells or printed "-" in them. Two of the PDFs are not
  soil reports.
- **`data/real/`**: annotations of the public reports, made by Claude Opus 5.5 and not reviewed
  by hand, and the gold built from them. The PDFs are not committed;
  `uv run python scripts/download_examples.py` fetches them and checks each against its gold. Rebuild the gold after editing an annotation:

  ```bash
  uv run soil-report-extraction gold from-annotations data/real/annotations --gold-dir data/real/gold
  ```

- **`gold from-run <run_id>`**: pre-fills a gold file from a run, to correct by hand.

The PP-StructureV3 baseline lives in [`baselines/pp_structure/`](baselines/pp_structure/).

## Development

```bash
uv run --all-extras pytest
uv run --all-extras ruff check . && uv run --all-extras ruff format --check .
uv run --all-extras mypy
```
