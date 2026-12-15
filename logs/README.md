# logs/

Aggregated run results, exactly as produced by the archived runs, gzip-compressed.
Nothing in this directory is regenerated or edited.

| file | contents |
|---|---|
| `main_results.csv.gz` | main table: ACC / EM / F1 / MCC per model x method x dataset |
| `main_results.txt.gz` | the same table with per-cell formatting |
| `ablation_results.csv.gz`, `.txt.gz` | 200-task ablation stream, pass rates with Wilson intervals |
| `analysis_results.csv.gz`, `.txt.gz` | auxiliary analyses (cost, depth, granularity) |
| `evo_memory_results.csv.gz`, `lifelong_agent_bench_results.csv.gz` | baseline runs |
| `self_streamicl_results.csv.gz` | Self-StreamICL evaluation output |
| `gemini25_flash_table6.csv.gz`, `gemini25_flash_table7.csv.gz` | the Gemini-1.5-flash re-run tables |
| `ablation_tables.xlsx`, `summary_tables.xlsx` | the spreadsheet summaries used during revision |

## What is *not* in this snapshot

Per-instance prediction logs, judge verdict logs (the JSON with `success`/`reason`
per subtask), perturbation traces and per-call telemetry were not committed to the
repository, so they are not part of this archive. Consequences:

* the task-level tables in `main_results.csv.gz` can be read and re-tabulated, but
  cannot be recomputed from raw predictions here;
* the judge--human agreement of 81.33% cannot be recomputed from the archived files
  alone, because the judge verdicts that were compared against
  `annotations/gold_300.jsonl` are not archived;
* no per-call token or price telemetry is available, so the cost column of the
  manuscript is reproducible only as a reported aggregate.

This is stated explicitly so that no reader assumes a stronger guarantee than the
archive supports.
