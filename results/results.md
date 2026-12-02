| approach | model | slice | docs | runs | critical err | F1 | precision | recall | core recall | review | advice leaks | grounding | metadata |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| read_locate | claude-haiku-5-5 | all | 17 | 17 | 11.1% | 0.924 | 89.1% | 95.9% | 95.7% | 8.9% | 0 | 94.6% | 98.6% |
| read_locate | claude-haiku-5-5 | split=dev | 15 | 15 | 12.5% | 0.919 | 88.1% | 96.1% | 96.2% | 10.7% | 0 | 93.7% | 100.0% |
| read_locate | claude-haiku-5-5 | split=test | 2 | 2 | 6.1% | 0.940 | 93.1% | 94.9% | 93.3% | 2.0% | 0 | 97.9% | 83.3% |
| read_locate | claude-haiku-5-5 | source=real | 7 | 7 | 17.8% | 0.873 | 81.5% | 94.1% | 93.3% | 4.7% | 0 | 98.1% | 95.2% |
| read_locate | claude-haiku-5-5 | source=synthetic | 10 | 10 | 3.3% | 0.973 | 97.1% | 97.5% | 97.3% | 13.3% | 0 | 91.5% | 100.0% |
| read_locate | claude-haiku-5-5 | language=en | 8 | 8 | 14.5% | 0.909 | 86.5% | 95.7% | 95.5% | 12.0% | 0 | 96.9% | 100.0% |
| read_locate | claude-haiku-5-5 | language=es | 1 | 1 | 3.6% | 0.982 | 96.4% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | language=fr | 1 | 1 | 39.3% | 0.690 | 60.6% | 80.0% | 77.8% | 15.2% | 0 | 95.0% | 100.0% |
| read_locate | claude-haiku-5-5 | language=hy | 3 | 3 | 4.1% | 0.962 | 96.2% | 96.2% | 95.7% | 5.8% | 0 | 92.0% | 100.0% |
| read_locate | claude-haiku-5-5 | language=it | 1 | 1 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 66.7% |
| read_locate | claude-haiku-5-5 | language=ru | 3 | 3 | 3.1% | 0.975 | 97.0% | 98.0% | 97.9% | 5.0% | 0 | 87.8% | 100.0% |
| read_locate | claude-haiku-5-5 | template=continued_style | 1 | 1 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | template=matrix_style | 2 | 2 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 32.5% | 0 | 84.3% | 100.0% |
| read_locate | claude-haiku-5-5 | template=nl_style | 1 | 1 | 12.5% | 0.894 | 87.5% | 91.3% | 90.5% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | template=per_sample_style | 1 | 1 | 3.7% | 0.963 | 96.3% | 96.3% | 95.8% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | template=protocol_style | 2 | 2 | 13.0% | 0.889 | 88.9% | 88.9% | 88.0% | 14.8% | 0 | 75.0% | 100.0% |
| read_locate | claude-haiku-5-5 | template=sidebar_style | 2 | 2 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | template=us_style | 1 | 1 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 7.7% | 0 | 92.3% | 100.0% |
| read_locate | claude-haiku-5-5 | input=digital | 12 | 12 | 13.2% | 0.904 | 86.1% | 95.2% | 94.9% | 3.5% | 0 | 98.4% | 98.0% |
| read_locate | claude-haiku-5-5 | input=scan | 5 | 5 | 3.1% | 0.976 | 97.6% | 97.6% | 97.5% | 24.4% | 0 | 84.7% | 100.0% |
| read_locate | claude-haiku-5-5 | augmented=false | 5 | 5 | 3.5% | 0.969 | 96.5% | 97.3% | 97.1% | 0.9% | 0 | 99.1% | 100.0% |
| read_locate | claude-haiku-5-5 | augmented=true | 5 | 5 | 3.1% | 0.976 | 97.6% | 97.6% | 97.5% | 24.4% | 0 | 84.7% | 100.0% |
| read_locate | claude-haiku-5-5 | blanks=false | 8 | 8 | 4.4% | 0.966 | 96.3% | 96.8% | 96.5% | 16.8% | 0 | 89.1% | 100.0% |
| read_locate | claude-haiku-5-5 | blanks=true | 2 | 2 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | status=Private | 2 | 2 | 6.1% | 0.940 | 93.1% | 94.9% | 93.3% | 2.0% | 0 | 97.9% | 83.3% |
| read_locate | claude-haiku-5-5 | status=Published sample | 3 | 3 | 28.7% | 0.820 | 71.7% | 95.7% | 96.5% | 5.4% | 0 | 98.5% | 100.0% |
| read_locate | claude-haiku-5-5 | status=Real report | 2 | 2 | 21.4% | 0.832 | 77.0% | 90.4% | 87.9% | 8.2% | 0 | 97.9% | 100.0% |
| read_locate | claude-haiku-5-5 | url=None | 2 | 2 | 6.1% | 0.940 | 93.1% | 94.9% | 93.3% | 2.0% | 0 | 97.9% | 83.3% |
| read_locate | claude-haiku-5-5 | url=https://agsci.psu.edu/aasl/soil-testing/fertility/handbooks/tree-fruits/forms/sample-soil-test-report-for-tree-fruits | 1 | 1 | 0.0% | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 92.3% | 100.0% |
| read_locate | claude-haiku-5-5 | url=https://chaparrillo.castillalamancha.es/sites/default/files/2025-07/analisis%20suelo.pdf | 1 | 1 | 3.6% | 0.982 | 96.4% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | url=https://cropandsoil.oregonstate.edu/sites/agscid7/files/crop-soil/soilhealthlab/shl-example-soil-report.pdf | 1 | 1 | 15.4% | 0.917 | 84.6% | 100.0% | 100.0% | 0.0% | 0 | 100.0% | 100.0% |
| read_locate | claude-haiku-5-5 | url=https://www.angers.fr/fileadmin/user_upload/annexe_ana_sol_chabrol.pdf | 1 | 1 | 39.3% | 0.690 | 60.6% | 80.0% | 77.8% | 15.2% | 0 | 95.0% | 100.0% |
| read_locate | claude-haiku-5-5 | url=https://www.scu.edu.au/media/scu-dep/services/environmental-analysis-laboratory/documents/Example-EAL-Soil-RA-PACK-003-Report.pdf | 1 | 1 | 43.8% | 0.713 | 58.5% | 91.2% | 92.0% | 9.4% | 0 | 100.0% | 100.0% |

| approach | model | values | wrong | AUROC |
|---|---|---:|---:|---:|
| read_locate | claude-haiku-5-5 | 495 | 54 | 0.597 |

| approach | model | propose if confidence ≥ | coverage | error rate among proposed |
|---|---|---:|---:|---:|
| read_locate | claude-haiku-5-5 | 1 | 73.5% | 8.2% |
| read_locate | claude-haiku-5-5 | 0.85 | 89.7% | 10.4% |
| read_locate | claude-haiku-5-5 | 0.7 | 91.1% | 11.1% |
| read_locate | claude-haiku-5-5 | 0.5 | 96.6% | 10.5% |
| read_locate | claude-haiku-5-5 | 0.3 | 97.4% | 10.4% |

| model | soil reports accepted | other documents rejected |
|---|---:|---:|
| claude-haiku-5-5 | 17/17 | 2/2 |
