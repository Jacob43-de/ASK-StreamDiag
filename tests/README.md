# tests/

| file | scope |
|---|---|
| `test_metrics.py` | Wilson interval, ACC, EM, macro-F1, multiclass MCC, permutation validity, cohort sizes |
| `test_dry_run.py` | the dry-run harness of the Gemini re-run package (no API key required) |

Run either with `pytest -q` or directly, e.g. `python tests/test_metrics.py`.
