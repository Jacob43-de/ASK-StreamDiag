# prompts/

| file | contents |
|---|---|
| `target_prompts.md` | zero-shot, few-shot, CoT, memory-context and GrowPrompt-feedback templates, verbatim |
| `dispatcher.md` | Stage-1 subtask-decomposition prompts for the three domains, verbatim |
| `judge_prompt.md` | Stage-2 judge prompt, verbatim |
| `subtask_taxonomy.md` | per-domain subtask keys and criteria, verbatim |
| `judge_rubric_M1_M4.md` | the domain-agnostic four-slot rubric used for cross-domain transfer |
| `diagnostic_set_P5.md` | `P_diag` (D1--D5), the MSU/PSK boundary rule, `P_repair` (R-CODE/R-TOOL/R-MED) |

Templates are copied byte-for-byte from `common/prompts.py` except the two rubric
files, which document the protocol text of the manuscript. Nothing here is a
paraphrase of the code.
