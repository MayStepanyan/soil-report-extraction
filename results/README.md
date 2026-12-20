# Results

Outputs of Claude Haiku 5.5 on 2 December 2026 and their scores against gold.

- `results.md`: every metric per slice (split, source, language, template, input), how
  well confidence separates right from wrong values, and what each propose threshold would do.
  Written by `soil-report-extraction eval --out`.
- `<model>/<report>/`, for the 5 public lab reports and the 10 validation reports:
  - `proposal.json`: what the backend receives (`docs/proposal.schema.json`);
  - `extraction.json`: the full internal output, with every check;
  - `eval.json`: matched, missed and wrong values against the gold, with reasons.

The gold each run was checked against is in `data/real/gold/` and `data/val/gold/` (same report
names). Gold for the synthetic reports is exact; gold for the public reports was made by Claude
Opus 5.5 and not reviewed by hand. The 2 orchard reports in the test set are private: their metrics are in
`results.md` (split `test`), their outputs and gold are not committed. Plot names in the public
reports' outputs are replaced by `[plot]`, since they name parcels.

Reproduce with the reports from `parsed_examples/SOURCES.md` in place:

```bash
uv run soil-report-extraction extract parsed_examples/*.pdf data/val/pdfs/*.pdf \
    --model anthropic:claude-haiku-5-5 --runs-dir runs/final
uv run soil-report-extraction eval --runs-dir runs/final \
    --gold-dir data/val/gold --gold-dir data/real/gold --out results.md
```
