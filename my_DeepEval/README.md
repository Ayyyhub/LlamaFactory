# my_DeepEval：面试范式 LLM 自动化评测框架

## 一、项目简介
针对「机器人 AI 面试」场景设计的大模型分层评测体系，共分为 S0（低级错误筛查）→ S1（面试范式得分）→ S2（事实准确性核验）三个阶段，当前仓库默认交付 **S0 离线批量评测** 与 **成对对比评测（pairwise）** 两个主流程。

## 二、评测边界
| 阶段 | 能力边界 | 评测指标 | 运行脚本 |
|------|----------|----------|----------|
| **S0** 低级错误筛查 | 脏话、幻觉、答非所问、格式错乱、长度异常、重复输出的快速过滤 | 低级错误扣分项（0/1 二分类 + 严重程度） | `eval_scripts/run_s0_offline.py` |
| **S1** 面试范式打分 | 结构化回答、STAR 法则、逻辑层次、表达流畅度 | 面试范式综合分（0~100 分） | 预留 `run_s1.py` |
| **S2** 事实准确性核验 | 简历/项目事实一致性、数据真实性、可溯源性 | 事实一致率（0~1） | 预留 `run_s2.py` |

## 三、运行方式（本地一键跑）
```bash
# 1. 装依赖
pip install -r requirements.txt

# 2. 跑 S0 离线批量评测（默认样题集 + 默认评委模型）
python eval_scripts/run_s0_offline.py

# 3. 跑成对对比（新模型 vs 基线模型）
python eval_scripts/run_pairwise.py --new-model your_model_v2 --baseline your_model_v1
```

## 四、目录结构说明
```
my_DeepEval/
├── requirements.txt          # 依赖清单
├── README.md                 # 项目说明、评测边界、运行方式
├── config/                   # 配置与阈值（改参数不动代码）
│   └── judge_config.yaml     # 评委模型配置、评分阈值、S0边界开关
├── data/                     # 测试集与输入数据（加题不动脚本）
│   └── benchmark/
│       └── s0_robot_ai_test.jsonl   # S0专属评测数据集（jsonl，一条一行）
├── metrics/                  # 自定义评测指标（核心，加新指标直接加文件）
│   ├── __init__.py
│   ├── s0_standard_metric.py   # 面试范式专属指标（S0低级错误/S1 STAR范式/S2占位）
│   └── deepeval_wrapper_metrics.py # 官方 DeepEval 通用指标的封装（答案相关性/忠实度/毒性/有用度），继承我们的 BaseMetric 接口
├── eval_scripts_method/             # 评测执行脚本（按场景分脚本，避免一个脚本堆所有逻辑）
│   ├── run_s0_offline.py     # S0离线批量评测主入口
│   └── run_pairwise.py       # 成对对比评测（新模型vs基线）
├── models/                   # 模型调用层（换模型只改这个文件，评测逻辑不动）
│   └── model_client.py       # 统一封装模型调用，方便切换不同微调版本
└── outputs/                  # 评测结果自动输出目录
    └── s0_report_20260926.json      # S0 报告样例
```

## 五、加新评测题 / 加新指标 / 加新模型的操作规范
- **加新题**：直接往 `data/benchmark/s0_robot_ai_test.jsonl` 追加一行 json，确保有 `question_id`、`question_type`、`prompt`、`reference_answer` 四个字段，无需改代码。
- **加新指标**：在 `metrics/` 下新建一个 `xxx_metric.py`，继承 `BaseMetric`（见 `interview_standard_metric.py`），在 `__init__.py` 注册即可。
- **换模型**：只改 `models/model_client.py` 的 `get_model_response()` 函数，评测脚本无需动。
