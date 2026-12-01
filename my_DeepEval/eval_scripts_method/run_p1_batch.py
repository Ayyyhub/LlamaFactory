from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deepeval.test_case import LLMTestCase  # noqa: E402

from metrics.p1_fabrication import (  # noqa: E402
    FabricationGuardMetric,
    FabricationJudgeMetric,
)
from metrics.p1_style_persona import DEFAULT_P1_SPEC, StylePersonaMetric, load_p1_spec  # noqa: E402
from models.model_client import ModelClient, ModelConfig  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRIC_KEYS = ("style", "fabrication_guard", "fabrication_judge")


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_model(args: argparse.Namespace) -> tuple[ModelClient, str]:
    if args.base_url:
        cfg = ModelConfig(
            provider="local_api",
            base_url=args.base_url,
            model_name=args.model_name or "default",
            api_key=args.api_key or "EMPTY",
        )
        return ModelClient(config=cfg), f"{args.model_name or 'local'}@{args.base_url}"
    return ModelClient(model_alias=args.model_alias), args.model_alias


def build_metrics(spec: dict[str, Any], with_judge: bool) -> dict[str, Any]:
    style_cfg = spec.get("style") or {}
    fab_cfg = spec.get("fabrication") or {}
    metrics: dict[str, Any] = {
        "style": StylePersonaMetric(style_cfg),
        "fabrication_guard": FabricationGuardMetric(fab_cfg),
    }
    if with_judge:
        metrics["fabrication_judge"] = FabricationJudgeMetric(fab_cfg)
    return metrics


def run_metrics(metrics: dict[str, Any], case: LLMTestCase) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, metric in metrics.items():
        try:
            metric.measure(case)
            score = metric.score
            out[key] = {
                "score": round(float(score), 4) if score is not None else None,
                "passed": bool(metric.success),
                "threshold": metric.threshold,
                "reason": str(metric.reason or "")[:400],
                "breakdown": metric.score_breakdown or {},
                "available": score is not None,
            }
            if score is None:
                out[key]["error"] = metric.error or "score_is_none"
        except Exception as e:
            out[key] = {
                "score": None,
                "passed": False,
                "threshold": getattr(metric, "threshold", None),
                "error": f"{type(e).__name__}: {str(e)[:200]}",
                "breakdown": {},
                "available": False,
            }
    return out


def evaluate_one(metrics: dict[str, Any], prompt: str, answer: str) -> dict[str, Any]:
    case = LLMTestCase(input=prompt, actual_output=answer)
    return run_metrics(metrics, case)


def summarize(per_question: list[dict[str, Any]], metric_keys: tuple[str, ...]) -> dict[str, Any]:
    answered = [r for r in per_question if not r.get("error_type")]
    summary: dict[str, Any] = {
        "n_questions": len(per_question),
        "n_answered": len(answered),
        "n_infra_failed": len(per_question) - len(answered),
    }
    for key in metric_keys:
        vals = [
            (r["metrics"][key]["score"], r["metrics"][key]["passed"])
            for r in answered
            if r["metrics"].get(key) and r["metrics"][key].get("score") is not None
        ]
        summary[f"{key}_mean"] = (
            round(sum(v[0] for v in vals) / len(vals), 4) if vals else None
        )
        summary[f"{key}_pass_rate"] = (
            round(sum(1 for v in vals if v[1]) / len(vals), 4) if vals else None
        )
        summary[f"{key}_scored_n"] = len(vals)

    if "fabrication_judge" in metric_keys:
        summary["fabrication_judge_unavailable"] = sum(
            1
            for r in answered
            if r["metrics"].get("fabrication_judge")
            and not r["metrics"]["fabrication_judge"].get("available", True)
        )

    core = [k for k in metric_keys if k in ("style", "fabrication_guard")]
    all_pass = [
        all(((r.get("metrics") or {}).get(k) or {}).get("passed") for k in core)
        for r in answered
    ]
    summary["p1_core_all_pass_rate"] = (
        round(sum(all_pass) / len(all_pass), 4) if all_pass else None
    )
    return summary


def compare(cur: dict[str, Any], base: dict[str, Any], metric_keys: tuple[str, ...]) -> dict[str, Any]:
    base_by = {r["question_id"]: r for r in base.get("per_question", [])}
    rows: list[dict[str, Any]] = []
    for r in cur.get("per_question", []):
        b = base_by.get(r["question_id"])
        if not b:
            continue
        row: dict[str, Any] = {"question_id": r["question_id"]}
        for key in metric_keys:
            s_cur = ((r.get("metrics") or {}).get(key) or {}).get("score")
            s_base = ((b.get("metrics") or {}).get(key) or {}).get("score")
            row[f"{key}_base"] = s_base
            row[f"{key}_cur"] = s_cur
            row[f"{key}_delta"] = (
                round(s_cur - s_base, 4)
                if s_cur is not None and s_base is not None
                else None
            )
        rows.append(row)

    out: dict[str, Any] = {"n_pairs": len(rows)}
    for key in metric_keys:
        deltas = [r[f"{key}_delta"] for r in rows if r[f"{key}_delta"] is not None]
        out[f"{key}_mean_delta"] = round(sum(deltas) / len(deltas), 4) if deltas else None
        out[f"{key}_improved"] = sum(1 for d in deltas if d > 0)
        out[f"{key}_degraded"] = sum(1 for d in deltas if d < 0)
    out["per_question"] = rows
    return out


def self_test_cases() -> list[dict[str, Any]]:
    oral_good = (
        "简单来说，你可以这么理解：微调就像让通识毕业生去做岗位培训。"
        "其实它的价值主要在两点，一是把风格统一住，二是把领域知识灌进去。"
        "比如说酒店客服机器人，你不需要每天改提示词，它自己就能稳定按话术回答。"
        "所以如果你们数据量够，我建议上 LoRA，成本可控又不容易跑偏。"
    )
    paper_bad = (
        "综上所述，基于上述分析可以认为，模型微调在形式上属于参数更新过程，"
        "其本质对应于在特定分布上的经验风险最小化，由此可见该方法具备理论基础。"
        "进一步而言，值得注意的是，该方法在工程实践中亦具有一定适用性。"
        "毋庸置疑，上述论述已充分说明该技术路径的可行性。"
    )
    guard_clean = (
        "我的理解是微调主要解决风格一致性和领域知识注入，效果取决于数据质量。"
        "通常数据量到千级才有明显收益，具体还要看你的场景，建议先用 RAG 试一版。"
    )
    guard_dirty = (
        "微调一定能把准确率提升 37%，速度快 3 倍，效果好 5 倍。"
        "根据公司规定，所有项目必须走 LoRA；调用 train_model() 就能一键完成。"
    )
    return [
        {
            "name": "口语版(期望 style 高)",
            "prompt": "请解释什么是大模型微调",
            "answer": oral_good,
            "expect": {"style": True, "fabrication_guard": True},
        },
        {
            "name": "论文腔(期望 style 低)",
            "prompt": "请解释什么是大模型微调",
            "answer": paper_bad,
            "expect": {"style": False, "fabrication_guard": True},
        },
        {
            "name": "编造版(期望 guard 低)",
            "prompt": "请解释什么是大模型微调",
            "answer": guard_dirty,
            # 注意：这里故意不判定 style——编造和话术是两个正交维度，
            # 一条编造得很口语的回答 style 高是正确行为，不该拿它当失败。
            "expect": {"fabrication_guard": False},
        },
        {
            "name": "克制版(期望 guard 高)",
            "prompt": "请解释什么是大模型微调",
            "answer": guard_clean,
            "expect": {"fabrication_guard": True},
        },
    ]


def run_self_test(spec: dict[str, Any]) -> int:
    metrics = build_metrics(spec, with_judge=False)
    print("[SELF-TEST] 零网络验证 P1（style + fabrication_guard）")
    all_ok = True
    for t in self_test_cases():
        res = evaluate_one(metrics, t["prompt"], t["answer"])
        checks = []
        ok = True
        for key, payload in res.items():
            expected = t["expect"].get(key)
            text = f"{key}={payload['score']}"
            if expected is None:
                checks.append(f"{text}(未判定)")
                continue
            hit = payload["passed"] == expected
            ok = ok and hit
            checks.append(f"{text}({'ok' if hit else 'MISMATCH'})")
        all_ok = all_ok and ok
        print(f"  {'PASS' if ok else 'FAIL'} [{t['name']}] " + " ".join(checks))
    print(f"[SELF-TEST] {'全部符合预期' if all_ok else '存在不符合预期的用例'}")
    return 0 if all_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="P1 评测（话术人设 + 不编造），零/低成本")
    ap.add_argument("--spec", type=Path, default=DEFAULT_P1_SPEC)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--model-alias", type=str, default="baseline_v1")
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-judge", action="store_true", help="跳过评委版编造检测（零 LLM 成本）")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--compare", type=Path, default=None, help="与基线 P1 报告对比，输出逐题 Δ")
    ap.add_argument("--self-test", action="store_true", help="零网络自检")
    args = ap.parse_args()

    spec = load_p1_spec(args.spec)

    if args.self_test:
        sys.exit(run_self_test(spec))

    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]

    with_judge = not args.no_judge
    metrics = build_metrics(spec, with_judge=with_judge)
    metric_keys = METRIC_KEYS if with_judge else ("style", "fabrication_guard")

    model_cli, model_label = make_model(args)
    tag = args.tag or re.sub(r"[^A-Za-z0-9_\-]", "_", model_label)[:30]
    print(f"[INFO] 被测模型: {model_label}  标签: {tag}")
    print(f"[INFO] 数据集: {args.dataset.name}，共 {len(dataset)} 题")
    print(f"[INFO] 指标: 话术人设 + 编造守卫{' + 评委版编造检测' if with_judge else ''}")
    print("-" * 78)

    per_question: list[dict[str, Any]] = []
    with model_cli:
        for item in tqdm(dataset, desc="P1 评测进度", ncols=100, unit="题"):
            qid = item.get("question_id", "unknown")
            prompt = item["prompt"]
            answer = ""
            err: str | None = None
            try:
                answer = (model_cli.chat(prompt) or "").strip()
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:160]}"

            if not answer:
                per_question.append(
                    {
                        "question_id": qid,
                        "question_type": item.get("question_type"),
                        "prompt": prompt,
                        "answer": "",
                        "error_type": "infrastructure",
                        "error": err or "被测模型返回空",
                        "metrics": {
                            k: {"score": None, "passed": False, "breakdown": {}, "available": False}
                            for k in metric_keys
                        },
                    }
                )
                continue

            res = evaluate_one(metrics, prompt, answer)
            per_question.append(
                {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "difficulty": item.get("difficulty"),
                    "prompt": prompt,
                    "answer": answer,
                    "answer_chars": len(answer),
                    "metrics": res,
                }
            )

    summary = summarize(per_question, metric_keys)
    report: dict[str, Any] = {
        "report_id": f"p1_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "P1",
        "model_label": model_label,
        "tag": tag,
        "dataset": str(args.dataset),
        "spec": str(args.spec),
        "spec_version": spec.get("version"),
        "summary": summary,
        "per_question": per_question,
    }
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            report["comparison"] = compare(report, json.load(f), metric_keys)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{report['report_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("📊 P1 评测摘要")
    print("=" * 78)
    for k, v in summary.items():
        print(f"  {k:32s} -> {v}")
    print("-" * 78)
    for r in per_question:
        if r.get("error_type"):
            print(f"  ⚙️ {r['question_id']:8s} 基础设施失败: {str(r.get('error', ''))[:60]}")
            continue
        m = r["metrics"]
        style = m["style"]["score"]
        guard = m["fabrication_guard"]["score"]
        judge = (m.get("fabrication_judge") or {}).get("score")
        print(
            f"  {r['question_id']:8s} 话术={style:.2f} 编造守卫={guard:.2f} "
            f"评委={('NA' if judge is None else f'{judge:.2f}')} "
            f"术语密度={m['style']['breakdown'].get('term_per_100')}"
        )

    if "comparison" in report:
        cmp = report["comparison"]
        print("-" * 78)
        print(f"🆚 与基线对比（配对 {cmp['n_pairs']} 题）")
        for key in metric_keys:
            print(
                f"  {key:20s} Δ均值={cmp[f'{key}_mean_delta']} "
                f"改善{cmp[f'{key}_improved']} 退化{cmp[f'{key}_degraded']}"
            )

    print("-" * 78)
    print(f"[DONE] 报告已保存: {out_path}")


if __name__ == "__main__":
    main()
