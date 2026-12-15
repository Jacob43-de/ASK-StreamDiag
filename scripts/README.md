# scripts/

Everything here executes with the standard library plus the packages pinned in
`../requirements.txt`.

## Runners

| file | role |
|---|---|
| `run_ask_streamdiag.py` | the ASK-StreamDiag pipeline (Stage 1 dispatcher, Stage 2 judge, Stage 3 profiling) for the Gemini re-run |
| `run_budget_controls.py`, `matched_budget_eval.py` | budget-matched controls |
| `baselines/*.py` | zero-shot, few-shot, CoT, Self-StreamICL, MAM-StreamICL, GrowPrompt, EvoMemory, LifelongAgentBench |
| `analysis/*.py` | ablation and auxiliary analyses (cost, depth, granularity) |
| `plot/*.py` | every quantitative figure |

The baseline files keep the runnable code of the original release; only the file
names were normalised (the original Chinese file names and the leading `01`--`05`
numbering are mapped in `../MANIFEST.csv`).

## Analysis and verification

| file | role |
|---|---|
| `stat_utils.py` | Wilson interval, ACC, EM, macro-F1, multiclass MCC -- stdlib only |
| `compute_metrics.py` | recompute the four metrics from per-instance records; `--verify-intervals` re-derives every interval quoted in the manuscript |
| `compute_agreement.py` | judge--human agreement and per-class precision/recall (needs the judge verdict log, which is not in this snapshot) |
| `make_splits.py` | regenerate `data_splits/permutations_S5.csv` |
| `reproduce_all_tables_and_figs.py` | single entry point for everything the archive can reproduce |

## Names quoted in the manuscript that are not files here

The Code availability statement lists `run_ds1000_docker.py`, `run_stabletoolbench.py`
and `heldout_repair_eval.py`. There is no DS-1000 sandbox driver, no StableToolBench
driver and no held-out repair harness in the repository this archive was built from,
so those three names have no counterpart. The repair counts reported in the
manuscript are therefore archived as results (`logs/`), not as a re-executable
evaluation. `scripts/analysis/ablation_and_analysis.py` contains the analysis-side
repair and ablation logic that *was* kept in the repository.
