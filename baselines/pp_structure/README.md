# Baseline: PP-StructureV3, then a text-only read

PP-StructureV3 parses each page (layout detection, table recognition, PP-OCRv5 text boxes). The
main package's read prompt then reads each page's parsed text, with no image. Values are grounded
by matching their text against the OCR words (line boxes split by character count), and the draft
goes through the main package's validation. Runs are written in the main run format, so `eval`
scores them as approach `parser`. Results and discussion: `docs/design.md` §3.

Optional and separate from the main package: it needs PaddlePaddle with CUDA 12.6 (tested on an
RTX 4060). PP-OCRv5 has no Armenian model.

```bash
cd baselines/pp_structure
uv sync

# parse once per language; results are cached in out/parsed/<sha256>/
uv run python run.py parse ../../parsed_examples/02_SCU_EAL_AU_en.pdf --lang en
uv run python run.py parse ../../data/val/pdfs/nl_style_ru.pdf --lang ru

# one read call per page, then the main package's checks
uv run python run.py extract FILE... --model anthropic:claude-haiku-5-5 --runs-dir ../../runs/baseline

cd ../.. && uv run --all-extras soil-report-extraction eval --runs-dir runs/baseline \
  --gold-dir data/val/gold --gold-dir data/real/gold
```
