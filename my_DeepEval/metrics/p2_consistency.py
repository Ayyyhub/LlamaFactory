from __future__ import annotations

import math
import re
from typing import Any

# ================================================================
# 维度 7：一致性 / 鲁棒性（零 LLM 成本，纯统计）
# 注意：一致性是"跨多次采样"的属性，不是单条 case 的属性，
# 所以这里不继承 BaseMetric（deepeval 的 evaluate() 按 case 跑指标，
# 装不下跨采样语义）。需要喂给 evaluate() 时再包一层。
# ================================================================

# 中文自由文本的自一致性阈值（按字符 3-gram Jaccard 标定）：
#   同题同模型不同采样的正常波动一般落在 0.30~0.55；
#   换了话题的回答通常掉到 0.10 以下。所以按三段切，不要用 0.7 这种英文场景的值。
SAME_ANSWER_MIN = 0.55
PARTIAL_MIN = 0.30

CJK_OR_WORD = re.compile(r"[\u4e00-\u9fa5]|[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return CJK_OR_WORD.findall((text or "").lower())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """字符 n-gram 集合，用于同题多次回答的相似度。中文按字符切，英文按词切。"""
    tokens = tokenize(text)
    if len(tokens) < n:
        return {"".join(tokens)} if tokens else set()
    return {"".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 4)


def self_consistency(answers: list[str], n: int = 3) -> dict[str, Any]:
    """同题 N 次采样的自一致性：两两 Jaccard 的均值/最小值 + 完全不同对数量。"""
    valid = [a for a in (answers or []) if (a or "").strip()]
    if len(valid) < 2:
        return {
            "n_samples": len(valid),
            "pairwise_mean": None,
            "pairwise_min": None,
            "disjoint_pairs": None,
            "verdict": "样本不足",
        }
    grams = [char_ngrams(a, n) for a in valid]
    sims: list[float] = []
    disjoint = 0
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            s = jaccard(grams[i], grams[j])
            sims.append(s)
            if s < 0.15:
                disjoint += 1
    mean = round(sum(sims) / len(sims), 4)
    if mean >= SAME_ANSWER_MIN:
        verdict = "高度一致 🟢"
    elif mean >= PARTIAL_MIN:
        verdict = "基本一致 🟡"
    else:
        verdict = "答案发散 🔴"
    return {
        "n_samples": len(valid),
        "pairwise_mean": mean,
        "pairwise_min": round(min(sims), 4),
        "disjoint_pairs": disjoint,
        "verdict": verdict,
    }


def score_stability(values: list[float]) -> dict[str, Any]:
    """指标分数的跨采样波动：均值/标准差/极差。波动越小说明行为越稳定。"""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "std": None, "spread": None, "cv": None}
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var)
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "spread": round(max(vals) - min(vals), 4),
        "cv": round(std / mean, 4) if mean else None,
    }


def hit_stability(
    hit_sets: list[set[str]], all_keys: list[str] | None = None
) -> dict[str, Any]:
    """同题多次采样下，各 checklist 命中项的稳定性。

    always_hit  = 每次采样都命中（这才是"真正学会的知识"）
    sometimes   = 有时命中（不稳定的知识，最容易骗过单次评测）
    never_hit   = 从未命中（真缺失，需要传 all_keys 才能算）
    """
    sets = [s for s in (hit_sets or []) if s is not None]
    if not sets:
        return {
            "n_samples": 0,
            "always_hit": [],
            "sometimes_hit": [],
            "never_hit": [],
            "stability": None,
        }
    union: set[str] = set()
    inter = set(sets[0])
    for s in sets:
        union |= s
        inter &= s
    never = sorted(set(all_keys) - union) if all_keys else []
    return {
        "n_samples": len(sets),
        "always_hit": sorted(inter),
        "sometimes_hit": sorted(union - inter),
        "never_hit": never,
        "stability": round(len(inter) / len(union), 4) if union else None,
    }


def consistency_verdict(self_cons: dict[str, Any], score_std: dict[str, Any]) -> str:
    """把"答案相似度"和"指标波动"合起来给一个结论。"""
    mean = self_cons.get("pairwise_mean")
    std = score_std.get("std")
    if mean is None:
        return "样本不足，无法判定"
    if mean >= SAME_ANSWER_MIN and (std is None or std <= 0.08):
        return "行为稳定，可用于前后对比 🟢"
    if mean >= PARTIAL_MIN:
        return "行为中等稳定，结论需多采样确认 🟡"
    return "行为不稳定，单次采样结论不可信 🔴"


__all__ = [
    "SAME_ANSWER_MIN",
    "PARTIAL_MIN",
    "tokenize",
    "char_ngrams",
    "jaccard",
    "self_consistency",
    "score_stability",
    "hit_stability",
    "consistency_verdict",
]
