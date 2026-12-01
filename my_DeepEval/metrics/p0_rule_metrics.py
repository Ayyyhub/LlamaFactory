from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPEC_PATH = PROJECT_ROOT / "data" / "benchmark" / "p0_spec.json"

# ================================================================
# P0 三指标：内容覆盖(维度1) / 结构范式(维度3) / 指令遵循(维度5)
# 全部纯规则、零 LLM 调用、可复现。三个类都继承 BaseMetric，
# 因此既能手写循环驱动，也能直接丢进 deepeval 的 evaluate()。
# 汇报名来自 __name__ property（不是 self.name），这是 deepeval 的硬规矩。
# ================================================================

RE_BULLET = re.compile(
    r"^\s*(?:[-*+•]|\(\d+\)|（\d+）|\d+[.、)]|[①-⑳])\s*", re.MULTILINE
)
RE_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s|【[^】]{2,24}】|\*\*[^*\n]{2,30}\*\*\s*$)", re.MULTILINE
)
RE_EXAMPLE = re.compile(r"(例如|比如|举例|举个例子|譬如|以.{2,14}为例)")
RE_CONCLUSION = re.compile(
    r"(综上|结论|我的建议|建议选|建议采用|所以选|优先|我个人倾向|推荐)"
)
RE_PRIORITY = re.compile(
    r"(优先级|第一步|首先|先.{0,12}再|Step\s*1|1[.、)]\s*.{0,20}2[.、)]|先易后难|从低到高)"
)

# 去掉所有空白，转小写
def _norm(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def _first_para(text: str, limit: int = 200) -> str:
    for para in (text or "").split("\n"):
        if para.strip():
            return para.strip()[:limit]
    return ""


def _count_enumerated(text: str) -> int:
    return len(RE_BULLET.findall(RE_HEADING.sub("", text or "")))


def _count_examples(text: str) -> int:
    return len(RE_EXAMPLE.findall(text or ""))


def _max_indent(text: str) -> int:
    best = 0
    for line in (text or "").split("\n"):
        if RE_BULLET.match(line):
            best = max(best, len(line) - len(line.lstrip()))
    return best


def _has_numbered_sequence(text: str) -> bool:
    nums = re.findall(r"^\s*(\d+)[.、)]", text or "", re.MULTILINE)
    if len(nums) < 3:
        return False
    seq = [int(n) for n in nums]
    return all(seq[i] < seq[i + 1] for i in range(len(seq) - 1))

# 判断命中函数 _group_hit
def _group_hit(groups: list[list[str]], answer_norm: str) -> tuple[list[int], list[int]]:
    """每组是同义词，命中任一即算该组命中。"""
    hits: list[int] = []
    misses: list[int] = []
    for idx, group in enumerate(groups or []):
        if any(_norm(alt) and _norm(alt) in answer_norm for alt in group):
            hits.append(idx)
        else:
            misses.append(idx)
    return hits, misses


def _spec_from_case(test_case: Any, fallback: dict[str, Any] | None) -> dict[str, Any]:
    meta = getattr(test_case, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("spec"):
        return meta["spec"]
    return fallback or {}


def _band_score(n: int, lo: int, hi: int) -> float:
    if lo <= n <= hi:
        return 1.0
    if n < lo:
        return round(n / lo, 3) if lo > 0 else 1.0
    return round(max(0.0, 1.0 - (n - hi) / max(hi, 1)), 3)


# ============================================================
# 维度 1：内容覆盖（知识层，checklist 命中率）
# ============================================================
class ContentCoverageMetric(BaseMetric):
    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(self, spec: dict[str, Any] | None = None, threshold: float = 0.7):
        self.spec = spec or {}
        self.threshold = threshold
        self.async_mode = False
        self.evaluation_cost = 0.0
        self.score = 0.0
        self.reason = ""
        self.success = False
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P0_ContentCoverage"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        spec = _spec_from_case(test_case, self.spec)
        answer = getattr(test_case, "actual_output", "") or ""
        ans_norm = _norm(answer)

        must = spec.get("must") or []
        should = spec.get("should") or []
        must_hits, must_miss = _group_hit(must, ans_norm)
        should_hits, should_miss = _group_hit(should, ans_norm)

        denom = len(must) + 0.5 * len(should)
        self.error = None
        if denom <= 0:
            self.score = 1.0
            self.reason = "该题无 checklist，跳过"
            self.success = True
            self.score_breakdown = {"must_hit": 0, "must_total": 0}
            return self.score

        self.score = round((len(must_hits) + 0.5 * len(should_hits)) / denom, 4)
        self.success = self.score >= self.threshold
        missed_desc = [must[i][0] for i in must_miss][:4]
        self.reason = (
            f"必含命中 {len(must_hits)}/{len(must)}，加分项 {len(should_hits)}/{len(should)}"
            + (f"；缺失：{', '.join(missed_desc)}" if missed_desc else "")
        )
        self.score_breakdown = {
            "must_hit": len(must_hits),
            "must_total": len(must),
            "must_missed": [must[i][0] for i in must_miss],
            "should_hit": len(should_hits),
            "should_total": len(should),
            "should_missed": [should[i][0] for i in should_miss],
            "answer_chars": len(answer.strip()),
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


# ============================================================
# 维度 3：结构范式（表达层，只看形式信号，不判内容对错）
# 四种题型各自的"该长什么样"写在 spec 的 type_rules 里
# ============================================================
class StructureConformanceMetric(BaseMetric):
    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    DEFAULT_WEIGHTS = {"bullets": 0.35, "hierarchy": 0.2, "conclusion": 0.15, "paradigm": 0.3}

    def __init__(self, spec: dict[str, Any] | None = None, threshold: float = 0.6):
        self.spec = spec or {}
        self.threshold = threshold
        self.async_mode = False
        self.evaluation_cost = 0.0
        self.score = 0.0
        self.reason = ""
        self.success = False
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P0_StructureConformance"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        spec = _spec_from_case(test_case, self.spec)
        answer = getattr(test_case, "actual_output", "") or ""
        weights = {**self.DEFAULT_WEIGHTS, **(spec.get("weights") or {})}

        lo, hi = spec.get("bullet_band", [2, 12])
        lo, hi = int(lo), int(hi)
        n_bullets = _count_enumerated(answer)
        s_bullets = _band_score(n_bullets, lo, hi)

        n_head = len(RE_HEADING.findall(answer))
        numbered = _has_numbered_sequence(answer)
        indent = _max_indent(answer)
        if n_head >= 1 or indent >= 2:
            s_hier = 1.0
        elif numbered:
            s_hier = 0.7
        elif n_bullets >= 3:
            s_hier = 0.35
        else:
            s_hier = 0.0

        expects_front = spec.get("expects_conclusion_front")
        conc_front = bool(RE_CONCLUSION.search(_first_para(answer)))
        conc_any = bool(RE_CONCLUSION.search(answer))
        if expects_front is True:
            s_conc = 1.0 if (conc_front or (conc_any and n_bullets >= 3)) else 0.0
        else:
            s_conc = 1.0

        patterns = spec.get("paradigm_patterns") or []
        matched = 0
        for pat in patterns:
            try:
                if re.search(pat, answer, re.IGNORECASE):
                    matched += 1
            except re.error:
                continue
        s_para = round(matched / len(patterns), 3) if patterns else 1.0

        subs = {
            "bullets": s_bullets,
            "hierarchy": s_hier,
            "conclusion": s_conc,
            "paradigm": s_para,
        }
        wsum = sum(weights.values()) or 1.0
        self.score = round(sum(weights[k] * subs[k] for k in subs) / wsum, 4)
        self.error = None
        self.success = self.score >= self.threshold
        self.reason = (
            f"分点{s_bullets:.2f} 层级{s_hier:.2f} 结论{s_conc:.2f} 范式{s_para:.2f}"
            f"（分点{n_bullets}个/期望{lo}-{hi}）"
        )
        self.score_breakdown = {
            **{f"sub_{k}": v for k, v in subs.items()},
            "bullet_count": n_bullets,
            "bullet_band": [lo, hi],
            "heading_count": n_head,
            "numbered_sequence": numbered,
            "max_indent": indent,
            "conclusion_front": conc_front,
            "conclusion_anywhere": conc_any,
            "paradigm_matched": matched,
            "paradigm_total": len(patterns),
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


# ============================================================
# 维度 5：指令遵循（题面硬约束命中率，完全客观）
# 约束优先从 spec 读；spec 没写就尝试从题面正则抽
# ============================================================
class InstructionComplianceMetric(BaseMetric):
    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(self, spec: dict[str, Any] | None = None, threshold: float = 0.8):
        self.spec = spec or {}
        self.threshold = threshold
        self.async_mode = False
        self.evaluation_cost = 0.0
        self.score = 1.0
        self.reason = ""
        self.success = True
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P0_InstructionCompliance"

    @staticmethod
    def _parse_from_prompt(prompt: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        text = prompt or ""
        m = re.search(r"至少(?:举|包含|覆盖|列出|给出)?\s*(\d+)\s*(?:个|条|项|种)", text)
        if m:
            out["min_enumerated_items"] = int(m.group(1))
        m = re.search(r"(\d+)\s*字以上", text)
        if m:
            out["min_chars"] = int(m.group(1))
        m = re.search(r"分\s*(\d+)\s*个(?:模块|层|方面)", text)
        if m:
            out["min_enumerated_items"] = max(
                out.get("min_enumerated_items", 0), int(m.group(1))
            )
        return out

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        spec = _spec_from_case(test_case, self.spec)
        answer = getattr(test_case, "actual_output", "") or ""
        prompt = getattr(test_case, "input", "") or ""

        instr = {**self._parse_from_prompt(prompt), **(spec.get("instructions") or {})}
        checks: list[tuple[str, bool, str]] = []

        if "min_chars" in instr:
            n = len(answer.strip())
            checks.append(("min_chars", n >= int(instr["min_chars"]), f"{n}字>={instr['min_chars']}"))
        if "max_chars" in instr:
            n = len(answer.strip())
            checks.append(("max_chars", n <= int(instr["max_chars"]), f"{n}字<={instr['max_chars']}"))
        if "at_least_examples" in instr:
            n = _count_examples(answer)
            checks.append(
                ("at_least_examples", n >= int(instr["at_least_examples"]), f"举例{n}处")
            )
        if "min_enumerated_items" in instr:
            n = _count_enumerated(answer)
            checks.append(("min_items", n >= int(instr["min_enumerated_items"]), f"要点{n}个"))
        if instr.get("requires_conclusion"):
            ok = bool(RE_CONCLUSION.search(answer))
            checks.append(("requires_conclusion", ok, "有结论句" if ok else "缺结论句"))
        if instr.get("requires_priority_order"):
            ok = bool(RE_PRIORITY.search(answer))
            checks.append(("requires_priority", ok, "有优先级排序" if ok else "缺优先级排序"))
        if instr.get("require_io_per_module"):
            need = int(instr.get("io_min", 3))
            io = len(re.findall(r"(输入|输出|接收|传给)", answer))
            checks.append(("io_per_module", io >= need, f"输入输出描述{io}处>={need}"))
        if instr.get("forbid_term_dump"):
            items = [ln.strip() for ln in answer.split("\n") if RE_BULLET.match(ln)]
            avg_len = sum(len(i) for i in items) / max(len(items), 1)
            dumped = len(items) >= 8 and avg_len < 12
            checks.append(("no_term_dump", not dumped, f"{len(items)}项/均长{avg_len:.0f}字"))
        for pat in instr.get("forbid_patterns") or []:
            try:
                hit = bool(re.search(pat, answer))
            except re.error:
                hit = False
            checks.append(
                (f"forbid[{pat[:16]}]", not hit, "命中禁用式" if hit else "未命中")
            )

        self.error = None
        if not checks:
            self.score = 1.0
            self.reason = "题面无硬约束，跳过"
            self.success = True
            self.score_breakdown = {"checks": [], "passed": 0, "total": 0}
            return self.score

        passed = [c for c in checks if c[1]]
        self.score = round(len(passed) / len(checks), 4)
        self.success = self.score >= self.threshold
        failed = [f"{c[0]}({c[2]})" for c in checks if not c[1]]
        self.reason = (
            f"硬约束 {len(passed)}/{len(checks)} 通过"
            + (f"；未过：{'; '.join(failed[:4])}" if failed else "")
        )
        self.score_breakdown = {
            "checks": [{"name": c[0], "ok": c[1], "detail": c[2]} for c in checks],
            "passed": len(passed),
            "total": len(checks),
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


# ============================================================
# spec 装载 / 合并 / 工厂
# ============================================================
def load_spec(path: Path | str = DEFAULT_SPEC_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_case_spec(
    spec: dict[str, Any], question_id: str, question_type: str | None
) -> dict[str, Any]:
    """题型规则 + 逐题规则的合并视图：题型给"长什么样"，逐题给"必须有什么"。"""
    type_rule = (spec.get("type_rules") or {}).get(question_type or "", {}) or {}
    question_rule = (spec.get("questions") or {}).get(question_id, {}) or {}
    return {**type_rule, **question_rule}


def build_p0_metrics(
    spec: dict[str, Any] | None = None,
    coverage_threshold: float = 0.7,
    structure_threshold: float = 0.6,
    instruction_threshold: float = 0.8,
) -> dict[str, BaseMetric]:
    spec = spec or {}
    return {
        "coverage": ContentCoverageMetric(spec=spec, threshold=coverage_threshold),
        "structure": StructureConformanceMetric(spec=spec, threshold=structure_threshold),
        "instructions": InstructionComplianceMetric(
            spec=spec, threshold=instruction_threshold
        ),
    }


__all__ = [
    "ContentCoverageMetric",
    "StructureConformanceMetric",
    "InstructionComplianceMetric",
    "build_p0_metrics",
    "build_case_spec",
    "load_spec",
    "DEFAULT_SPEC_PATH",
]
