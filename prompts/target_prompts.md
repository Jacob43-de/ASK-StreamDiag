# Target-model prompts (verbatim)
Extracted unmodified from `common/prompts.py` of the release.

## Zero-shot

### `ds_1000`

```text
你是Python编程专家。根据用户问题生成正确的代码。
用户问题：{question}
输出要求：只输出代码，不要解释。
```

### `ddxplus`

```text
你是医学诊断专家。根据患者信息给出最可能的诊断结果。
患者信息：{question}
输出要求：只输出诊断结果名称，不要解释。
```

### `toolbench`

```text
你是工具调用专家。根据用户问题选择最合适的API并输出调用参数。
用户问题：{question}
输出要求：输出API名称和JSON格式的调用参数，不要解释。
```

## Few-shot

### `ds_1000` (demonstrations)

```json
[
  {
    "question": "Select rows where Col1 > 5 from the DataFrame",
    "answer": "df[df['Col1'] > 5]"
  },
  {
    "question": "Sort the DataFrame by Col2 in descending order",
    "answer": "df.sort_values('Col2', ascending=False)"
  },
  {
    "question": "Calculate the mean of Col3 grouped by Type",
    "answer": "df.groupby('Type')['Col3'].mean()"
  }
]
```

### `ddxplus` (demonstrations)

```json
[
  {
    "question": "患者男性，65岁，突发胸痛伴大汗，有高血压病史",
    "answer": "急性心肌梗死"
  },
  {
    "question": "患者女性，30岁，转移性右下腹痛伴发热，麦氏点压痛",
    "answer": "急性阑尾炎"
  },
  {
    "question": "患者儿童，发热3天，口腔黏膜斑，皮肤红色斑丘疹",
    "answer": "麻疹"
  }
]
```

### `toolbench` (demonstrations)

```json
[
  {
    "question": "What is the weather like in Beijing today?",
    "answer": "API_name: get_weather\n参数: {\"city\": \"Beijing\"}"
  },
  {
    "question": "Calculate the square root of 144",
    "answer": "API_name: calculate_sqrt\n参数: {\"number\": 144}"
  },
  {
    "question": "Send an email to john@example.com with subject 'Hello'",
    "answer": "API_name: send_email\n参数: {\"to\": \"john@example.com\", \"subject\": \"Hello\"}"
  }
]
```

### few-shot assembly template (`build_few_shot_prompt`)

```text
以下是几个{demo_label}示例：
{example_text}
{demo_instruction}
{input_label}：{question}
{answer_label}：
```

Per-domain strings for the placeholders are in `build_few_shot_prompt()` of `common/prompts.py`.

## Chain-of-thought

### `ds_1000`

```text
请一步步思考如何回答用户的问题，最后输出对应的 Python 代码（用```python...```包裹）。
用户问题：{question}
逐步推理：
```

### `ddxplus`

```text
请一步步思考患者的症状和可能的病因，最后给出最可能的诊断结果。
患者信息：{question}
逐步推理：
```

### `toolbench`

```text
请一步步思考用户的需求，分析需要调用什么工具，最后输出API名称和调用参数。
用户问题：{question}
逐步推理：
```

## Streaming memory context (`build_memory_prompt`)

```text
你是专业的AI助手。参考以下示例回答新问题。
参考示例：
{memory_text}
用户问题：{question}
只输出{task}，不要解释。
```

## GrowPrompt feedback context (`build_grow_prompt`)

```text
以下是历史问答记录及正确性反馈，请参考后回答新问题。
{example_text}
现在处理新问题，只输出{task}，不要解释。
用户问题：{question}
{task}：
```
