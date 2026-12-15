# configs/

`hyperparameters.yaml` holds the frozen values used in every reported run
(`B=16`, `P=5`, `tau_low=0.2`, `tau_high=0.8`, judge temperature `0.2`, routing
interval 50 steps, `S=5`, repair seed 42).

`models.csv` lists the roles and the six target models. The `snapshot_identifier`
column is **empty in this snapshot**: the original runs addressed the models through
vendor aliases and the dated snapshot strings were not retained in the run
configuration files. Treat this column as documentation of a gap, not as evidence
that snapshots were pinned. Per-model unit prices were not logged per call either;
the only cost information in the manuscript is the aggregate `USD / 1k tasks` column
of the cost table, which is measured end-to-end rather than derived from a price list.

Two naming conventions coexist in the release and are kept as they were found: the
aggregate tables (`logs/main_results.csv.gz`) use `Zhipu-GLM-4` and
`Gemini-1.5-flash`, while the per-record cohort (`annotations/gold_300.jsonl`) uses
`GLM-4` and `Gemini-2.5-flash` for the corresponding slots. Match them before
joining the two files.
