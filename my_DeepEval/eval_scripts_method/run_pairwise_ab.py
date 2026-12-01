from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from metrics.llm_judge import judge_chat  # noqa: E402
from models.model_client import ModelClient, ModelConfig  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ================================================================
# P2：配对盲评 A/B
# 为什么不用绝对分：绝对分对"回答长度"有稳定偏好，微调后回答普遍变长，
# 会凭空得出"微调有效"。盲评只问"哪份更好"，并且随机交换槽位，
# 长度偏好和评分尺度漂移都被压住了。
# ================================================================

PAIRWISE_PROMPT = """
你是资深技术面试官。下面两份回答针对同一道面试题，来自不同模型。
请判断哪一份更像"能直接说出口的资深候选人回答"：
结构清楚、口语化、有取舍有边界，不背书、不堆术语。

注意：不要因为回答更长就给高分；长而空的回答应当判低。

【面试题目】
{question}

【回答1】
{ans1}

【回答2】
{ans2}

【输出格式-必须严格按以下 2 行，不要任何额外内容】
判定：1
理由：（30字以内）
""".strip()


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_report_answers(path: Path) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        report = json.load(f)
    out: dict[str, str] = {}
    for row in report.get("per_question", []) or []:
        qid = row.get("question_id")
        answer = row.get("answer")
        if qid and answer:
            out[qid] = answer
    return out


def a_in_slot1(question_id: str, seed: int) -> bool:
    """确定性随机：同 seed 下每题槽位固定，保证可复现。"""
    digest = hashlib.md5(f"{question_id}:{seed}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 2 == 0


def parse_verdict(raw: str) -> str | None:
    m = re.search(r"判定[：:]\s*(平手|1|2|一|二)", raw or "")
    if not m:
        return None
    token = m.group(1)
    if token == "平手":
        return "tie"
    return "1" if token in ("1", "一") else "2"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sign_test(wins_a: int, wins_b: int) -> dict[str, Any]:
    n = wins_a + wins_b
    if n == 0:
        return {"n": 0, "z": None, "p_two_sided": None}
    z = (wins_b - wins_a) / math.sqrt(n)
    p = 2 * (1 - _norm_cdf(abs(z)))
    return {"n": n, "z": round(z, 3), "p_two_sided": round(min(p, 1.0), 4)}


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


def build_answers(
    args: argparse.Namespace,
) -> tuple[dict[str, str], dict[str, str], str, str]:
    """两种取答方式：读已有报告（零模型成本）或现场跑两个模型。"""
    if args.report_a and args.report_b:
        ans_a = load_report_answers(args.report_a)
        ans_b = load_report_answers(args.report_b)
        return ans_a, ans_b, f"report:{args.report_a.name}", f"report:{args.report_b.name}"

    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]

    def make(url: str | None, alias: str | None, name: str | None) -> tuple[ModelClient, str]:
        if url:
            return (
                ModelClient(
                    config=ModelConfig(
                        provider="local_api",
                        base_url=url,
                        model_name=name or "default",
                        api_key=args.api_key or "EMPTY",
                    )
                ),
                f"{name or 'local'}@{url}",
            )
        return ModelClient(model_alias=alias), str(alias)

    cli_a, label_a = make(args.base_url_a, args.alias_a, args.model_name_a)
    cli_b, label_b = make(args.base_url_b, args.alias_b, args.model_name_b)
    ans_a: dict[str, str] = {}
    ans_b: dict[str, str] = {}
    with cli_a, cli_b:
        for item in tqdm(dataset, desc="生成两份回答", ncols=100, unit="题"):
            qid = item.get("question_id")
            if not qid:
                continue
            try:
                ans_a[qid] = (cli_a.chat(item["prompt"]) or "").strip()
            except Exception:
                ans_a[qid] = ""
            try:
                ans_b[qid] = (cli_b.chat(item["prompt"]) or "").strip()
            except Exception:
                ans_b[qid] = ""
    return ans_a, ans_b, label_a, label_b


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 配对盲评 A/B（随机交换槽位，压住长度偏好）")
    ap.add_argument("--report-a", type=Path, default=None, help="A 阵营的已有报告(需含 per_question[].answer)")
    ap.add_argument("--report-b", type=Path, default=None)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--alias-a", type=str, default="baseline_v1")
    ap.add_argument("--alias-b", type=str, default=None)
    ap.add_argument("--base-url-a", type=str, default=None)
    ap.add_argument("--base-url-b", type=str, default=None)
    ap.add_argument("--model-name-a", type=str, default=None)
    ap.add_argument("--model-name-b", type=str, default=None)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42, help="槽位随机种子，同种子结果可复现")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="只演示槽位/长度，不调评委")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()

    if not (args.report_a and args.report_b) and not (args.base_url_a or args.alias_a):
        print("[ERROR] 要么给 --report-a/--report-b，要么给模型地址/别名")
        sys.exit(2)

    ans_a, ans_b, label_a, label_b = build_answers(args)
    qids = [q for q in ans_a if q in ans_b and ans_a[q] and ans_b[q]]
    if not qids:
        print("[ERROR] 没有可配对的问题（需要两份回答都非空）")
        sys.exit(2)

    questions = {r["question_id"]: r["prompt"] for r in load_dataset(args.dataset) if r.get("question_id")}

    rows: list[dict[str, Any]] = []
    for qid in tqdm(sorted(qids), desc="盲评中", ncols=100, unit="题"):
        a_first = a_in_slot1(qid, args.seed)
        slot1, slot2 = (ans_a[qid], ans_b[qid]) if a_first else (ans_b[qid], ans_a[qid])
        row: dict[str, Any] = {
            "question_id": qid,
            "a_in_slot": 1 if a_first else 2,
            "len_a": len(ans_a[qid]),
            "len_b": len(ans_b[qid]),
            "delta_len_b_minus_a": len(ans_b[qid]) - len(ans_a[qid]),
        }
        if args.dry_run:
            row["verdict"] = "skipped"
            rows.append(row)
            continue

        prompt = PAIRWISE_PROMPT.format(
            question=questions.get(qid, ""), ans1=slot1, ans2=slot2
        )
        try:
            raw = judge_chat(prompt, max_tokens=400)
        except Exception as e:
            row["verdict"] = "error"
            row["error"] = f"{type(e).__name__}: {str(e)[:160]}"
            rows.append(row)
            continue

        slot_verdict = parse_verdict(raw)
        reason = re.search(r"理由[：:]\s*(.+)", raw or "")
        row["judge_reason"] = (reason.group(1).strip()[:80] if reason else "")
        if slot_verdict is None:
            row["verdict"] = "error"
            row["error"] = "judge_format_error"
            row["raw"] = (raw or "")[:200]
        elif slot_verdict == "tie":
            row["verdict"] = "tie"
        else:
            winner_is_a = (slot_verdict == "1") == a_first
            row["verdict"] = "a" if winner_is_a else "b"
        rows.append(row)

    scored = [r for r in rows if r.get("verdict") in ("a", "b", "tie")]
    wins_a = sum(1 for r in scored if r["verdict"] == "a")
    wins_b = sum(1 for r in scored if r["verdict"] == "b")
    ties = sum(1 for r in scored if r["verdict"] == "tie")
    errs = [r for r in rows if r.get("verdict") == "error"]

    decided = wins_a + wins_b
    summary: dict[str, Any] = {
        "label_a": label_a,
        "label_b": label_b,
        "n_pairs": len(rows),
        "n_decided": decided,
        "n_ties": ties,
        "n_judge_errors": len(errs),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "win_rate_b_excluding_ties": round(wins_b / decided, 4) if decided else None,
        "sign_test": sign_test(wins_a, wins_b),
    }
    if scored:
        len_delta = [abs(r["delta_len_b_minus_a"]) for r in scored if r["verdict"] != "tie"]
        outcome = [1 if r["verdict"] == "b" else -1 for r in scored if r["verdict"] != "tie"]
        delta_signed = [r["delta_len_b_minus_a"] for r in scored if r["verdict"] != "tie"]
        summary["length_bias_corr"] = pearson([float(d) for d in delta_signed], [float(o) for o in outcome])
        summary["mean_abs_len_delta"] = round(sum(len_delta) / len(len_delta), 1) if len_delta else None
        rate = summary["win_rate_b_excluding_ties"] or 0
        if rate >= 0.65:
            summary["overall_conclusion"] = f"B({label_b}) 明显更好 🟢"
        elif rate <= 0.35:
            summary["overall_conclusion"] = f"A({label_a}) 明显更好 🔴"
        else:
            summary["overall_conclusion"] = "两者基本持平 🟡"

    report = {
        "report_id": f"pairwise_ab_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "P2-pairwise-ab",
        "seed": args.seed,
        "dry_run": bool(args.dry_run),
        "summary": summary,
        "per_question": rows,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{report['report_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("📊 配对盲评摘要")
    print("=" * 78)
    for k, v in summary.items():
        print(f"  {k:30s} -> {v}")
    print("-" * 78)
    for r in rows:
        print(
            f"  {r['question_id']:8s} 判定={r.get('verdict')} "
            f"A槽位={r['a_in_slot']} Δlen={r['delta_len_b_minus_a']:+d} "
            f"{str(r.get('judge_reason', ''))[:40]}"
        )
    print("-" * 78)
    print(f"[DONE] 报告已保存: {out_path}")


if __name__ == "__main__":
    main()
