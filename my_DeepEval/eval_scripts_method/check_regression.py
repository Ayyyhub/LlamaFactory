from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

# ================================================================
# P2：遗忘回归检查（只读两份报告，零模型、零评委成本）
# 核心是四象限判读：
#   coverage 降 + structure 升 = 灾难性遗忘（术语变漂亮了，知识掉了）
#   coverage 升 + structure 升 = 真提升
#   coverage 平 + structure 升 = 只学到格式骨架
#   都平                    = 无变化（这时任何"涨分"都该怀疑是噪声）
# ================================================================

P0_KEYS = ("coverage", "structure", "instructions")
P1_KEYS = ("style", "fabrication_guard", "fabrication_judge")


def load_report(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_keys(report: dict[str, Any]) -> tuple[str, ...]:
    for row in report.get("per_question", []) or []:
        metrics = row.get("metrics") or {}
        if "coverage" in metrics:
            return P0_KEYS
        if "style" in metrics:
            return P1_KEYS
    return ()


def score_of(row: dict[str, Any], key: str) -> float | None:
    m = (row.get("metrics") or {}).get(key) or {}
    v = m.get("score")
    return float(v) if v is not None else None


def idx(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["question_id"]: r for r in report.get("per_question", []) if r.get("question_id")}


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def verdict_p0(cov_d: float | None, st_d: float | None, drop: float, rise: float) -> str:
    if cov_d is None or st_d is None:
        return "数据缺失"
    if cov_d <= -drop:
        return "灾难性遗忘 🔴"
    if cov_d >= drop and st_d >= rise:
        return "真提升 🟢"
    if st_d >= rise and abs(cov_d) < drop:
        return "只学到格式骨架 🟡"
    if abs(cov_d) < drop and abs(st_d) < rise:
        return "无变化 ⚪"
    return "混合变化 ⚠️"


def verdict_p1(style_d: float | None, guard_d: float | None, drop: float, rise: float) -> str:
    if style_d is None:
        return "数据缺失"
    g = guard_d if guard_d is not None else 0.0
    if style_d >= rise and g <= -drop:
        return "话术变好但编造变多 🔴"
    if style_d >= rise and g >= -0.02:
        return "话术提升且风险未升 🟢"
    if style_d <= -drop:
        return "话术退化 🔴"
    if abs(style_d) < rise:
        return "无明显变化 ⚪"
    return "混合变化 ⚠️"


def main() -> None:
    ap = argparse.ArgumentParser(description="遗忘回归检查：对比两份 P0/P1 报告")
    ap.add_argument("--base", type=Path, required=True, help="基线报告（微调前）")
    ap.add_argument("--cur", type=Path, required=True, help="当前报告（微调后）")
    ap.add_argument("--drop", type=float, default=0.05, help="判定下降的阈值（默认 0.05）")
    ap.add_argument("--rise", type=float, default=0.03, help="判定上升的阈值（默认 0.03）")
    ap.add_argument("--json-out", type=Path, default=None, help="额外把结果写成 json")
    args = ap.parse_args()

    base_rep = load_report(args.base)
    cur_rep = load_report(args.cur)
    keys = detect_keys(cur_rep) or detect_keys(base_rep)
    if not keys:
        print("[ERROR] 无法识别报告类型（既没有 coverage 也没有 style 指标）")
        raise SystemExit(2)

    base_by, cur_by = idx(base_rep), idx(cur_rep)
    common = [q for q in cur_by if q in base_by]

    rows: list[dict[str, Any]] = []
    for qid in common:
        b, c = base_by[qid], cur_by[qid]
        row: dict[str, Any] = {"question_id": qid}
        for key in keys:
            sb, sc = score_of(b, key), score_of(c, key)
            row[f"{key}_base"] = sb
            row[f"{key}_cur"] = sc
            row[f"{key}_delta"] = round(sc - sb, 4) if (sb is not None and sc is not None) else None
        len_b = b.get("answer_chars") or len(b.get("answer") or "")
        len_c = c.get("answer_chars") or len(c.get("answer") or "")
        row["len_base"], row["len_cur"] = len_b, len_c
        row["len_delta"] = len_c - len_b
        if keys is P0_KEYS or keys == P0_KEYS:
            row["verdict"] = verdict_p0(
                row["coverage_delta"], row["structure_delta"], args.drop, args.rise
            )
        else:
            row["verdict"] = verdict_p1(
                row["style_delta"], row.get("fabrication_guard_delta"), args.drop, args.rise
            )
        rows.append(row)

    stats: dict[str, Any] = {"n_pairs": len(rows), "keys": list(keys)}
    for key in keys:
        deltas = [r[f"{key}_delta"] for r in rows if r[f"{key}_delta"] is not None]
        stats[f"{key}_mean_delta"] = round(sum(deltas) / len(deltas), 4) if deltas else None
        stats[f"{key}_improved"] = sum(1 for d in deltas if d > 0)
        stats[f"{key}_degraded"] = sum(1 for d in deltas if d < 0)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    stats["verdict_counts"] = counts

    len_deltas = [float(r["len_delta"]) for r in rows]
    focus_key = "coverage_delta" if "coverage_delta" in (rows[0] if rows else {}) else "style_delta"
    focus_vals = [r.get(focus_key) for r in rows]
    pairs = [(float(l), float(f)) for l, f in zip(len_deltas, focus_vals) if f is not None]
    stats["length_vs_score_corr"] = (
        pearson([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
    )
    stats["mean_len_delta"] = round(sum(len_deltas) / len(len_deltas), 1) if len_deltas else None

    print("=" * 82)
    print(f"遗忘回归检查  base={args.base.name}  cur={args.cur.name}")
    print("=" * 82)
    for k, v in stats.items():
        print(f"  {k:26s} -> {v}")
    print("-" * 82)
    for r in rows:
        print(
            f"  {r['question_id']:8s} "
            + " ".join(
                f"{k[:4]}={r[f'{k}_delta']:+.2f}" if r.get(f"{k}_delta") is not None
                else f"{k[:4]}=NA"
                for k in keys
            )
            + f"  Δlen={r['len_delta']:+d}  {r['verdict']}"
        )

    if stats["length_vs_score_corr"] is not None and stats["length_vs_score_corr"] > 0.5:
        print("-" * 82)
        print(
            "  ⚠️ 长度与分数涨幅高度正相关 "
            f"(r={stats['length_vs_score_corr']})："
            "当前指标很可能被'回答变长'带动，不能据此认定微调有效。"
        )

    if args.json_out:
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "base": str(args.base),
            "cur": str(args.cur),
            "stats": stats,
            "per_question": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[DONE] 已写出: {args.json_out}")


if __name__ == "__main__":
    main()
