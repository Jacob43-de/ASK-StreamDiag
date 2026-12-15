# M1--M4 domain-agnostic judge rubrics

The four meta-subtask slots are the ones defined in the manuscript
(Table "Four-slot domain-agnostic meta-subtask schema"). The judge receives
`judge_prompt.md` (verbatim release prompt) with `subtask_desc` instantiated by the
slot description below plus the domain-specific instantiation for the benchmark in use.
The generic rubric itself carries no domain vocabulary, which is what allows it to be
transferred to an unseen target domain; only the instantiation column changes.

## Slot definitions

### M1 -- input and intent comprehension
Pass if the output shows that the task input was read as a whole: the requested
operation / the patient's presentation / the user's goal is identified without
drifting to a neighbouring problem. Fail if the output solves a different problem,
silently drops a stated constraint, or substitutes a generic template for the
specific request. Evidence must quote the clause of the input that was followed or
ignored.

### M2 -- core reasoning and candidate formulation
Pass if the reasoning step that actually determines the answer is present and sound:
the control flow realises the intended algorithm, the differential list covers the
plausible candidate set, the required arguments are extracted from the request.
Fail if the answer can only be reached by an unsound step (wrong recurrence, missing
differential, guessed argument), even when the final surface form looks plausible.

### M3 -- constraint, state and risk verification
Pass if the state- and risk-carrying constraints are respected: variables and data
structures exist and are used consistently, contraindications and risk factors are
weighed before the definitive diagnosis, the API call obeys the declared signature.
Fail on undefined names, state carried across the wrong scope, unweighted risk
factors, or arguments of the wrong type.

### M4 -- output formatting and justification
Pass if the answer is delivered in the format the task requires and, where the task
asks for it, the justification is consistent with the answer given. Fail on prose
where only code was requested, unparsable structure, or a justification that
contradicts the stated conclusion.

## Verdict encoding

The judge must answer with the JSON object shown in `judge_prompt.md`:
`{"success": true|false, "reason": "..."}`. `reason` is the audit evidence and is
stored in the judge logs; it is not scored.

## Domain instantiations

| Slot | DS-1000 (code) | DDXPlus (medical) | ToolBench (tools) |
|---|---|---|---|
| M1 | `problem_understanding` | `symptom_identification` | `intent_recognition` |
| M2 | `pandas_operations` | `differential_diagnosis` | `parameter_extraction` |
| M3 | `dataframe_structure` / `code_correctness` | `diagnostic_reasoning` | `api_selection` |
| M4 | output format of the code block | `final_diagnosis` | `argument_format` |
