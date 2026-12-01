from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_P1_SPEC = PROJECT_ROOT / "data" / "benchmark" / "p1_spec.json"

# ================================================================
# 维度 4：话术人设指纹（零 LLM 成本）
# 回答"微调有没有学到语气/话术/口语化"，全部是形式统计，不判内容对错。
# 关键设计：术语密度用"区间分带"而不是"越多越好" —— 术语过密恰恰是
# "背书感"的典型特征，正好是微调容易学过头的地方。
# ================================================================

ORAL_MARKERS = [
    "其实", "说白了", "简单说", "换句话说", "你可以这么理解", "举个例子说",
    "举个例子", "对吧", "也就是", "相当于", "打个比方", "这么说", "就好比",
]
PERSONA_MARKERS = ["你", "您", "我们", "咱们", "大家"]
BOOKISH_MARKERS = [
    "综上所述", "由此可见", "基于上述分析", "总而言之", "综上", "如上所述",
    "进一步而言", "值得注意的是", "毋庸置疑",
]
SENT_SPLIT = re.compile(r"[。！？!?；;\n]")


def _per100(count: int, n_chars: int) -> float:
    return round(count * 100.0 / n_chars, 3) if n_chars else 0.0


def _band(value: float, lo: float, hi: float) -> float:
    """区间内满分，偏低按比例给分，偏高线性衰减（术语过密要扣分）。"""
    if lo <= value <= hi:
        return 1.0
    if value < lo:
        return round(value / lo, 3) if lo > 0 else 1.0
    return round(max(0.0, 1.0 - (value - hi) / max(hi, 1.0)), 3)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if len(s.strip()) >= 2]


def load_p1_spec(path: Path | str = DEFAULT_P1_SPEC) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class StylePersonaMetric(BaseMetric):
    """话术人设：口语化 / 对话感 / 术语密度 / 背诵感 / 句长 / 开场模板 / 句长波动。"""

    _required_params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

    DEFAULT_WEIGHTS = {
        "oral": 0.2, "persona": 0.15, "term_band": 0.2,
        "bookish": 0.15, "sent_len": 0.15, "opening": 0.05, "variance": 0.1,
    }

    def __init__(self, style_cfg: dict[str, Any] | None = None, threshold: float = 0.6):
        cfg = style_cfg or {}
        self.cfg = cfg
        self.threshold = float(cfg.get("threshold", threshold))
        self.async_mode = False
        self.evaluation_cost = 0.0
        self.score = 0.0
        self.reason = ""
        self.success = False
        self.error = None
        self.score_breakdown = {}

    @property
    def __name__(self):
        return "P1_StylePersona"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        cfg = self.cfg
        answer = getattr(test_case, "actual_output", "") or ""
        text = answer.strip()
        n_chars = len(text)
        self.error = None

        if n_chars == 0:
            self.score, self.success = 0.0, False
            self.reason = "空回答"
            self.score_breakdown = {"empty": True}
            return self.score

        weights = {**self.DEFAULT_WEIGHTS, **(cfg.get("weights") or {})}
        sents = _sentences(text)
        lens = [len(s) for s in sents] or [n_chars]
        avg_len = sum(lens) / len(lens)
        mean_len = avg_len or 1.0
        var = sum((x - mean_len) ** 2 for x in lens) / len(lens)
        cv = (var ** 0.5) / mean_len

        n_oral = sum(text.count(m) for m in ORAL_MARKERS)
        n_persona = sum(text.count(m) for m in PERSONA_MARKERS)
        terms = [str(t).lower() for t in (cfg.get("terms") or [])]
        low = text.lower()
        n_term = sum(low.count(t) for t in terms if t)
        n_bookish = sum(text.count(m) for m in BOOKISH_MARKERS)

        oral_p = _per100(n_oral, n_chars)
        persona_p = _per100(n_persona, n_chars)
        term_p = _per100(n_term, n_chars)

        oral_lo, oral_hi = cfg.get("oral_band", [0.8, 6.0])
        persona_lo, persona_hi = cfg.get("persona_band", [0.4, 5.0])
        term_lo, term_hi = cfg.get("term_band", [0.4, 4.0])
        len_lo, len_hi = cfg.get("sent_len_band", [15, 45])

        subs = {
            "oral": _band(oral_p, float(oral_lo), float(oral_hi)),
            "persona": _band(persona_p, float(persona_lo), float(persona_hi)),
            "term_band": _band(term_p, float(term_lo), float(term_hi)),
            "bookish": (
                1.0 if n_bookish <= int(cfg.get("bookish_max", 1))
                else round(max(0.0, 1.0 - 0.4 * (n_bookish - int(cfg.get("bookish_max", 1)))), 3)
            ),
            "sent_len": _band(avg_len, float(len_lo), float(len_hi)),
            "opening": (
                1.0 if any(t in text[:60] for t in (cfg.get("opening_templates") or []))
                else 0.5
            ),
            "variance": (
                1.0 if cv >= float(cfg.get("cv_min", 0.18))
                else round(cv / float(cfg.get("cv_min", 0.18)), 3)
            ),
        }

        wsum = sum(weights.values()) or 1.0
        self.score = round(sum(weights[k] * subs[k] for k in subs) / wsum, 4)
        self.success = self.score >= self.threshold
        self.reason = (
            f"口语{subs['oral']:.2f}({oral_p}/百字) 对话感{subs['persona']:.2f} "
            f"术语{subs['term_band']:.2f}({term_p}/百字) 背诵感{subs['bookish']:.2f} "
            f"句长{subs['sent_len']:.2f}({avg_len:.0f}字) 波动{subs['variance']:.2f}"
        )
        self.score_breakdown = {
            **{f"sub_{k}": v for k, v in subs.items()},
            "char_len": n_chars,
            "sentence_count": len(sents),
            "avg_sentence_len": round(avg_len, 2),
            "sentence_cv": round(cv, 3),
            "oral_markers": n_oral,
            "oral_per_100": oral_p,
            "persona_markers": n_persona,
            "persona_per_100": persona_p,
            "term_hits": n_term,
            "term_per_100": term_p,
            "bookish_markers": n_bookish,
            "opening_hit": subs["opening"] == 1.0,
        }
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


__all__ = ["StylePersonaMetric", "load_p1_spec", "DEFAULT_P1_SPEC"]
