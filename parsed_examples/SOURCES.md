# Report sources

Soil lab reports used for development and evaluation of the extraction feature.
Public reports were downloaded on 2026-11-30. Local filenames follow `<nn>_<lab>_<country>_<lang>.pdf`.

## Licensing and data policy

None of these reports is open source or openly licensed. The public ones are **publicly available**, and copyright stays with each lab or publisher. They are used here only for evaluation and are referenced by link.

- **The PDFs are not committed to this repository.** `parsed_examples/` is git-ignored except this file. `uv run python scripts/download_examples.py` downloads each file from its Source URL below into `parsed_examples/` under the file name given, and checks it against the sha256 in `data/real/gold/manifest.jsonl` that gold files are matched by.
- **What the repo does commit:** our own ground-truth annotations (values, units, page and bounding-box references) and model outputs, both derived from these reports.
- **Personal data:** reports marked *Real report* are genuine customer reports from public filings. They name real people and addresses. Annotations and outputs never copy client names, addresses, parcel IDs or other personal fields. Only the measurements and the lab's metadata are kept.
- **Private reports** (supplied by AygiGen) are never committed. Their annotations go in the repo only if AygiGen approves.

Status key:
- **Published sample:** an example report the lab published to explain its format.
- **Real report:** a genuine report that appears inside a public document.
- **Private:** supplied confidentially with the task.

## Public reports

| # | File | Lab | Country | Lang | Status | Personal data | Notes | Source |
|---|------|-----|---------|------|--------|---------------|-------|--------|
| 01 | 01_penn_state_tree_fruit_US_en.pdf | Penn State Agricultural Analytical Services Lab | US | en | Published sample | Fictional names | Required by the task. Tree fruit (apples), deficient/optimum/exceeds bars, recommendations | https://agsci.psu.edu/aasl/soil-testing/fertility/handbooks/tree-fruits/forms/sample-soil-test-report-for-tree-fruits |
| 02 | 02_SCU_EAL_AU_en.pdf | Southern Cross University EAL | AU | en | Published sample | Placeholders | Two-page agricultural pack, "Desirable" ranges by soil texture | https://www.scu.edu.au/media/scu-dep/services/environmental-analysis-laboratory/documents/Example-EAL-Soil-RA-PACK-003-Report.pdf |
| 03 | 03_oregon_state_SHL_US_en.pdf | Oregon State Soil Health Lab | US | en | Published sample | Blank fields | Several samples in one table, "BQL" values | https://cropandsoil.oregonstate.edu/sites/agscid7/files/crop-soil/soilhealthlab/shl-example-soil-report.pdf |
| 04 | 04_CSR_ubeda_ES_es.pdf | CSR Laboratorio (Ensayos y Validaciones S.L.), Úbeda | ES | es | Real report | Yes: client name and address | Three-page agricultural fertility report, 2024 | https://chaparrillo.castillalamancha.es/sites/default/files/2025-07/analisis%20suelo.pdf |
| 05 | 05_LARCA_FR_fr.pdf | LARCA, Chambre d'agriculture Pays de la Loire | FR | fr | Real report | Possibly: parcel and site details | "Bulletin de résultats – analyses de terre", 2021 | https://www.angers.fr/fileadmin/user_upload/annexe_ana_sol_chabrol.pdf |

## Private reports (not committed)

| File | Lab | Lang | Status | Notes |
|------|-----|------|--------|-------|
| AGRI Italy Soil 2022 A6-45cm.pdf | AGRI 2000 Italia | it | Private | Supplied by AygiGen. Orchard in Armenia |
| Eurofins-Apple-Soil-SampleN4 A6 1.PDF | Eurofins | — | Private | Supplied by AygiGen |
