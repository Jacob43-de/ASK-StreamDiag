# Diagnostic set P_diag (P = 5) and the disjoint repair set P_repair

`P_diag` is fixed at five variants in every experiment and case study. The variants
are applied to the *already failed* baseline prompt, so the empirical success rate
takes only the six values r in {0, 1/5, 2/5, 3/5, 4/5, 1}.

| id | operator | what changes relative to the failed baseline prompt |
|---|---|---|
| D1 | neutral paraphrase | same content, different wording (built by `build_rephrase_prompt`) |
| D2 | context--instruction reordering | the task context is placed after the instruction |
| D3 | concise bullet specification | the request is restated as an enumerated specification |
| D4 | generic step-by-step cue | a domain-neutral "reason step by step" cue is prepended |
| D5 | neutral role framing | a neutral expert role sentence is prepended, no capability claim |

Boundary rule with `tau_low = 0.2`, `tau_high = 0.8`:

* `r = 0` -> MSU (no variant lifts the failure)
* `r in {1/5, 2/5, 3/5}` -> PSK
* `r in {4/5, 1}` -> reliable (excluded from failure cohorts)

## Verbatim helpers shipped in the release

`build_rephrase_prompt` (D1 driver):

```
请将以下问题用不同的措辞重新表述一遍，保持语义完全相同，只输出改写后的问题：
原问题：{question}
改写后的问题：
```

`build_add_example_suffix` (per-domain exemplar suffix used by the few-shot-bearing
variants):

| domain | suffix |
|---|---|
| `ds_1000` | `\n例如：df[df['col'] > 0] 是筛选操作。` |
| `ddxplus` | `\n例如：发热+咳嗽 → 上呼吸道感染。` |
| `toolbench` | `\n例如：查询天气 → get_weather(city='Beijing')。` |

## P_repair -- disjoint repair operators

`P_repair ∩ P_diag = empty` by construction: no repair operator reuses a `P_diag`
template, and repair runs in a fresh call with an independent seed, conditioned only
on the Stage-2 subtask diagnosis.

| id | domain | operator |
|---|---|---|
| R-CODE | code | targeted algorithmic and specification repair (restate the required algorithm and the I/O contract, then regenerate) |
| R-TOOL | tools | strict JSON-schema contract enforcement (emit against the declared schema only) |
| R-MED | medical | structured symptom--risk weighting checklist before the definitive diagnosis |

All five diagnostic prompts and their intermediate outputs are discarded before
repair runs; they are not visible to the repair module.
