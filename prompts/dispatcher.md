# Dispatcher / subtask-decomposition prompts (verbatim)
Extracted unmodified from `common/prompts.py` (`build_decomposition_prompt`).

## `ds_1000`

```text
任务：将用户的编程问题拆解为代码生成所需的子步骤：
用户问题：{question}
请输出：
1. 需要理解的问题目标
2. 涉及的DataFrame结构
3. 需要执行的Pandas操作
4. 输出格式要求
```

## `ddxplus`

```text
任务：将患者的诊断问题拆解为诊断推理所需的子步骤：
患者信息：{question}
请输出：
1. 关键症状提取
2. 可能的鉴别诊断
3. 诊断推理逻辑
4. 最终诊断
```

## `toolbench`

```text
任务：将用户的工具调用问题拆解为API调用所需的子步骤：
用户问题：{question}
请输出：
1. 用户意图识别
2. 需要调用的API
3. 需要提取的参数
4. 参数格式要求
```
