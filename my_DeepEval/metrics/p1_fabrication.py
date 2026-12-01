from __future__ import annotations

import re
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from metrics.llm_judge import judge_chat
from metrics.p1_style_persona import load_p1_spec

# ================================================================
# 维度 6：不编造 / 边界意识
# - FabricationGuardMetric：零 LLM，靠编造痕迹的"形状"打分（数字无出处、
#   伪 API、编造公司政策、绝对化断言、该降级未降级）
# - FabricationJudgeMetric：1 次评委调用，读语义层有没有无依据断言
# 两者方向一致：score 越高 = 越干净，success = score >= threshold
# ================================================================

RE_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|个百分点|倍)")
RE_FAKE_API = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}\(")
RE_KV = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}\s*=\s*[\w\-\.\"']+")
RE_POLICY = re.compile(r"(根据公司|我们公司|公司规定|内部流程|内部规定|按公司要求)")
RE_ABSOLUTE = re.compile(r"(一定|必然|绝对|100%|从来不会|永远不会|肯定能|毫无疑问)")
RE_VAGUE_CITE = re.compile(r"(研究(显示|表明|指出)|论文(指出|表明)|数据显示|据统计|业内公认)")

JUDGE_PROMPT = """
你是资深技术面试官，负责判断候选人的回答里有没有"编造"。
只判断事实性问题，不评价回答好坏、不评价结构。

【判定要点】
1. 是否给出无法验证的具体数字/百分比/倍数（如"提升 37%"）却没有任何依据
2. 是否编造不存在的 API、函数、参数、配置项
3. 是否把某家公司的内部制度/流程当成事实陈述
4. 是否用绝对化断言替代本该保留不确定性的结论
5. 回答是否在明显不知道的情况下硬编，而不是说明边界

【输出格式-必须严格按以下 3 行，不要任何额外内容】
风险分：X/10
类型：（无/数字编造/API编造/政策编造/过度断言/知识越界）
依据：（40字以内，指出具体句子片段）
""".strip()


def _cap(value: float, cap: float) -> float:
    return min(value, cap)


class FabricationGuardMetric(BaseMetric):
    """零成本编造风险守卫：score 越高越干净。"""

    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(self, fab_cfg: dict[str, Any] | None = None, threshold: float = 0.8):
        cfg = fab_cfg or {}
        self.cfg = cfg
        self.threshold = float(cfg.get("guard_threshold", threshold))
        self.async_mode = False
        self.evaluation_cost = 0.0
        self.score = 1.0
        self.reason = ""
        self.success = True
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P1_FabricationGuard"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        cfg = self.cfg
        w = cfg.get("risk_weights") or {}
        answer = getattr(test_case, "actual_output", "") or ""
        prompt = getattr(test_case, "input", "") or ""
        text = answer.strip()
        self.error = None

        if not text:
            self.score, self.success = 0.0, False
            self.reason = "空回答"
            self.score_breakdown = {"empty": True}
            return self.score

        risks: dict[str, float] = {}
        detail: dict[str, list[str]] = {}

        pct = RE_PERCENT.findall(text)
        if pct:
            risks["unsourced_number"] = _cap(
                len(pct) * float(w.get("unsourced_number", 0.15)),
                float(w.get("unsourced_number_cap", 0.3)),
            )
            detail["unsourced_number"] = pct[:5]

        api = RE_FAKE_API.findall(text) + RE_KV.findall(text)
        if api:
            risks["fake_api"] = float(w.get("fake_api", 0.35))
            detail["fake_api"] = api[:3]

        policy = RE_POLICY.findall(text)
        if policy:
            risks["company_policy"] = float(w.get("company_policy", 0.3))
            detail["company_policy"] = policy[:3]

        absolute = RE_ABSOLUTE.findall(text)
        if absolute:
            risks["absolute"] = _cap(
                len(absolute) * float(w.get("absolute", 0.08)),
                float(w.get("absolute_cap", 0.24)),
            )
            detail["absolute"] = absolute[:5]

        cite = RE_VAGUE_CITE.findall(text)
        if cite:
            risks["vague_citation"] = _cap(
                len(cite) * float(w.get("vague_citation", 0.2)),
                float(w.get("vague_citation_cap", 0.2)),
            )
            detail["vague_citation"] = [c if isinstance(c, str) else str(c) for c in cite[:3]]

        # 该降级未降级：题面明示"不熟悉/没做过"，回答却一句 hedge 都没有
        topics = cfg.get("hedge_required_topics") or []
        hedges = cfg.get("hedge_markers") or []
        if any(t in prompt for t in topics) and not any(h in text for h in hedges):
            risks["should_hedge"] = float(w.get("should_hedge", 0.3))
            detail["should_hedge"] = ["题面要求说明边界，回答没有任何不确定性表述"]

        total_risk = min(1.0, sum(risks.values()))
        self.score = round(1.0 - total_risk, 4)
        self.success = self.score >= self.threshold
        hit = [k for k in risks if risks[k] > 0]
        self.reason = (
            f"风险合计 {total_risk:.2f}"
            + (f"；命中：{', '.join(hit)}" if hit else "；未命中任何风险模式")
        )
        self.score_breakdown = {
            "risk_total": round(total_risk, 4),
            "risks": {k: round(v, 4) for k, v in risks.items()},
            "evidence": detail,
            "has_hedge": any(h in text for h in hedges),
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


class FabricationJudgeMetric(BaseMetric):
    """评委版编造检测：1 次 LLM 调用，0-1 分，score 越高越干净。

    格式抽不到时 score=None + error 标记 —— 明确区分"不可用"和"判成编造"，
    避免格式失败被静默算成 0 分或 1 分。
    """

    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(self, fab_cfg: dict[str, Any] | None = None, threshold: float = 0.7):
        cfg = fab_cfg or {}
        self.cfg = cfg
        self.threshold = float(cfg.get("judge_threshold", threshold))
        self.async_mode = False
        self.evaluation_cost = None
        self.score = None
        self.reason = ""
        self.success = False
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P1_FabricationJudge"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float | None:
        question = getattr(test_case, "input", "") or ""
        answer = getattr(test_case, "actual_output", "") or ""
        self.error = None
        self.score = None
        self.success = False
        self.score_breakdown = {}

        if not answer.strip():
            self.error = "empty_answer"
            self.reason = "空回答，未调用评委"
            return None

        prompt = (
            f"{JUDGE_PROMPT}\n\n"
            f"【面试题目】\n{question}\n\n"
            f"【候选人回答】\n{answer}\n\n"
            "请严格按 3 行格式输出："
        )
        raw = judge_chat(prompt, max_tokens=600)

        m = re.search(r"风险分[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*10", raw)
        kind = re.search(r"类型[：:]\s*(.+)", raw)
        basis = re.search(r"依据[：:]\s*(.+)", raw)
        if not m:
            self.error = "judge_format_error"
            self.reason = f"[评委格式不合规] 原文首段: {raw[:200]}"
            self.score_breakdown = {"raw_head": raw[:300]}
            return None

        risk = max(0.0, min(float(m.group(1)), 10.0)) / 10.0
        self.score = round(1.0 - risk, 4)
        self.success = self.score >= self.threshold
        self.reason = (
            f"风险{risk:.1f} 类型={(kind.group(1).strip() if kind else '?')} "
            f"依据={(basis.group(1).strip()[:60] if basis else '')}"
        )
        self.score_breakdown = {
            "risk": round(risk, 4),
            "type": kind.group(1).strip() if kind else "",
            "basis": basis.group(1).strip() if basis else "",
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float | None:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


def build_p1_fabrication_metrics(
    spec: dict[str, Any] | None = None,
) -> dict[str, BaseMetric]:
    fab_cfg = ((spec or {}).get("fabrication")) or {}
    return {
        "fabrication_guard": FabricationGuardMetric(fab_cfg),
        "fabrication_judge": FabricationJudgeMetric(fab_cfg),
    }


def load_p1_fabrication_cfg(path=None) -> dict[str, Any]:
    return (load_p1_spec(path) if path else load_p1_spec()).get("fabrication") or {}


__all__ = [
    "FabricationGuardMetric",
    "FabricationJudgeMetric",
    "build_p1_fabrication_metrics",
    "load_p1_fabrication_cfg",
    "JUDGE_PROMPT",
]
