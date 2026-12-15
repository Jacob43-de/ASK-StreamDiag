# Per-domain subtask taxonomy (verbatim)
Extracted unmodified from `common/prompts.py` (`SUBTASKS_BY_DATASET`).

## `ds_1000`

| key | criterion |
|---|---|
| `problem_understanding` | 正确理解用户的编程需求和目标 |
| `dataframe_structure` | 正确识别DataFrame的结构、列名和数据类型 |
| `pandas_operations` | 正确选择和实现Pandas操作（筛选、分组、聚合等） |
| `code_correctness` | 生成的代码语法正确且能正确运行 |

## `ddxplus`

| key | criterion |
|---|---|
| `symptom_identification` | 正确识别患者的关键症状和体征 |
| `differential_diagnosis` | 正确列出可能的鉴别诊断 |
| `diagnostic_reasoning` | 基于症状和病史的诊断推理逻辑正确 |
| `final_diagnosis` | 最终诊断结果与金标一致 |

## `toolbench`

| key | criterion |
|---|---|
| `intent_recognition` | 正确理解用户的意图和需求 |
| `api_selection` | 正确选择最合适的API工具 |
| `parameter_extraction` | 正确提取API调用所需的参数 |
| `argument_format` | 参数格式和类型正确 |
