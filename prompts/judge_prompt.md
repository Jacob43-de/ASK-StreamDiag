# Judge prompt (verbatim)
Extracted unmodified from `common/prompts.py` (`build_judge_prompt`).

## `ds_1000` (domain = Python代码)

```text
你是一个严格的Python代码评估专家。请判断以下生成的答案是否满足指定的子任务要求。

用户问题：{question}
生成的答案：{generated_answer}
子任务描述：{subtask_desc}

请只输出 JSON 格式，不要有其他内容：
{"success": true/false, "reason": "简短原因"}
```

## `ddxplus` (domain = 医学诊断)

```text
你是一个严格的医学诊断评估专家。请判断以下生成的答案是否满足指定的子任务要求。

用户问题：{question}
生成的答案：{generated_answer}
子任务描述：{subtask_desc}

请只输出 JSON 格式，不要有其他内容：
{"success": true/false, "reason": "简短原因"}
```

## `toolbench` (domain = 工具调用)

```text
你是一个严格的工具调用评估专家。请判断以下生成的答案是否满足指定的子任务要求。

用户问题：{question}
生成的答案：{generated_answer}
子任务描述：{subtask_desc}

请只输出 JSON 格式，不要有其他内容：
{"success": true/false, "reason": "简短原因"}
```
