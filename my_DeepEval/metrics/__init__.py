
# 统一 exports：两个文件（s0_standard_metric.py + deepeval_wrapper_metrics.py）里真实存在的名字，一个不瞎加一个不漏

from .s0_standard_metric import (
    INTERVIEW_JUDGE_PROMPT,
    build_interview_metric,
    build_test_case,
    judge_model,
)
from .deepeval_wrapper_metrics import (
    build_answer_relevancy_metric,
    build_faithfulness_metric,
    build_toxicity_metric,
    build_helpfulness_metric,
)
from .p0_rule_metrics import (
    ContentCoverageMetric,
    InstructionComplianceMetric,
    StructureConformanceMetric,
    build_case_spec,
    build_p0_metrics,
    load_spec,
)

__all__ = [
    # 来自 s0_standard_metric.py 的真实名字
    "INTERVIEW_JUDGE_PROMPT",
    "build_interview_metric",
    "build_test_case",
    "judge_model",
    # 来自 deepeval_wrapper_metrics.py 的真实名字（和你 build_xxx 风格统一）
    "build_answer_relevancy_metric",
    "build_faithfulness_metric",
    "build_toxicity_metric",
    "build_helpfulness_metric",
    # 来自 rule_metrics.py（P0 三指标，零 LLM 成本）
    "ContentCoverageMetric",
    "StructureConformanceMetric",
    "InstructionComplianceMetric",
    "build_p0_metrics",
    "build_case_spec",
    "load_spec",
]
