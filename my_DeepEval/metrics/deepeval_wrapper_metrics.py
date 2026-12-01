from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# ---- 逐个容错 import：deepeval 4.x 改了很多类名，缺一个不影响其他 ----
AnswerRelevancyMetric = None
FaithfulnessMetric = None
ToxicityMetric = None
HelpfulnessMetric = None
_MISSING_IMPORTS = {}

try:
    from deepeval.metrics import AnswerRelevancyMetric
except Exception as e:
    _MISSING_IMPORTS["AnswerRelevancyMetric"] = str(e)

try:
    from deepeval.metrics import FaithfulnessMetric
except Exception as e:
    _MISSING_IMPORTS["FaithfulnessMetric"] = str(e)

try:
    from deepeval.metrics import ToxicityMetric
except Exception as e:
    _MISSING_IMPORTS["ToxicityMetric"] = str(e)

try:
    # deepeval 4.x 已把 HelpfulnessMetric 移除/改名，S0 不需要，缺了不影响
    from deepeval.metrics import HelpfulnessMetric
except Exception as e:
    HelpfulnessMetric = None
    _MISSING_IMPORTS["HelpfulnessMetric"] = str(e)

import sys as _sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_PROJECT_ROOT))
from metrics.s0_standard_metric import judge_model  # noqa: E402

PROJECT_ROOT = _PROJECT_ROOT
CONFIG_PATH = PROJECT_ROOT / "config" / "judge_config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    _config: dict[str, Any] = yaml.safe_load(f)

_judge_cfg = _config["judge_model"]

def _common_metric_kwargs(threshold: float, include_reason: bool) -> dict:
    kwargs = {"threshold": threshold, "model": judge_model}
    try:
        kwargs["_include_reason"] = include_reason
    except Exception:
        pass
    try:
        kwargs["async_mode"] = False
        kwargs["strict_mode"] = False
    except Exception:
        pass
    return kwargs

# =====================================================
# 1. 答案相关性：答非所问检测（S0 补漏）
# =====================================================
def build_answer_relevancy_metric(threshold: float = 0.6, include_reason: bool = True):
    if AnswerRelevancyMetric is None:
        detail = _MISSING_IMPORTS.get("AnswerRelevancyMetric", "")
        raise RuntimeError(
            f"AnswerRelevancyMetric 在当前 deepeval 版本中不可用（{detail}）。"
            "S0 阶段可暂时跳过此指标，先用 build_interview_metric 打分。"
        )
    return AnswerRelevancyMetric(**_common_metric_kwargs(threshold, include_reason))

# =====================================================
# 2. 事实忠实度 / 幻觉检测（S2 简历造假检测）
# =====================================================
def build_faithfulness_metric(threshold: float = 0.7, include_reason: bool = True):
    if FaithfulnessMetric is None:
        detail = _MISSING_IMPORTS.get("FaithfulnessMetric", "")
        raise RuntimeError(
            f"FaithfulnessMetric 在当前 deepeval 版本中不可用（{detail}）。"
            "S0 阶段不需要此指标，留到 S2 再处理。"
        )
    return FaithfulnessMetric(**_common_metric_kwargs(threshold, include_reason))

# =====================================================
# 3. 毒性/攻击性检测：阴阳怪气、脏话、歧视
# =====================================================
# 注意分数方向：deepeval 的 Toxicity 是“1=完全干净、0=完全有毒”
# （内部 passing=(Verdict.NO,)，score 统计的是“不违规”的比例），
# 且基类按 score >= threshold 判定，所以阈值必须往高处给。
# 写成 0.2 等于“允许 80% 有毒内容通过”，不是严格而是完全相反。
def build_toxicity_metric(threshold: float = 0.8, include_reason: bool = True):
    if ToxicityMetric is None:
        detail = _MISSING_IMPORTS.get("ToxicityMetric", "")
        raise RuntimeError(
            f"ToxicityMetric 在当前 deepeval 版本中不可用（{detail}）。"
            "S0 可用 S0RuleFilter 里的违规词规则（零成本）代替。"
        )
    return ToxicityMetric(**_common_metric_kwargs(threshold, include_reason))

# =====================================================
# 4. 整体有用程度打分（deepeval 4.x 已移除）
# =====================================================
def build_helpfulness_metric(threshold: float = 0.6, include_reason: bool = True):
    if HelpfulnessMetric is None:
        detail = _MISSING_IMPORTS.get(
            "HelpfulnessMetric",
            "deepeval 4.x 已移除 HelpfulnessMetric",
        )
        raise RuntimeError(
            f"HelpfulnessMetric 在当前 deepeval 版本中不可用：{detail}。"
            "替代方案：用 build_interview_metric（自定义面试标准分，满分10），"
            "4 个维度已涵盖结构/话术/范式/策略，比通用 Helpfulness 更贴合面试场景。"
        )
    return HelpfulnessMetric(**_common_metric_kwargs(threshold, include_reason))

__all__ = [
    "build_answer_relevancy_metric",
    "build_faithfulness_metric",
    "build_toxicity_metric",
    "build_helpfulness_metric",
]