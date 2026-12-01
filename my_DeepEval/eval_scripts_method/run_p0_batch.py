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

from metrics.p0_rule_metrics import (  # noqa: E402
    DEFAULT_SPEC_PATH,
    build_case_spec,
    build_p0_metrics,
    load_spec,
)
from models.model_client import ModelClient, ModelConfig  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRIC_KEYS = ("coverage", "structure", "instructions")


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


def run_metrics(metrics: dict[str, Any], case: LLMTestCase) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in METRIC_KEYS:
        metric = metrics[key]
        try:
            metric.measure(case)
            out[key] = {
                "score": round(float(metric.score), 4),
                "passed": bool(metric.success),
                "threshold": metric.threshold,
                "reason": str(metric.reason or "")[:400],
                "breakdown": metric.score_breakdown or {},
            }
        except Exception as e:
            out[key] = {
                "score": None,
                "passed": False,
                "threshold": getattr(metric, "threshold", None),
                "error": f"{type(e).__name__}: {str(e)[:200]}",
                "breakdown": {},
            }
    return out


def evaluate_one(
    metrics: dict[str, Any],
    prompt: str,
    answer: str,
    reference: str | None,
    question_id: str,
    question_type: str | None,
    spec: dict[str, Any],
) -> dict[str, Any]:
    case = LLMTestCase(
        input=prompt,
        actual_output=answer,
        expected_output=reference,
        metadata={
            "question_id": question_id,
            "question_type": question_type,
            "spec": build_case_spec(spec, question_id, question_type),
        },
    )
    return run_metrics(metrics, case)


def summarize(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [r for r in per_question if not r.get("error_type")]
    summary: dict[str, Any] = {
        "n_questions": len(per_question),
        "n_answered": len(answered),
        "n_infra_failed": len(per_question) - len(answered),
    }
    for key in METRIC_KEYS:
        scores: list[float] = []
        passes: list[bool] = []
        for r in answered:
            m = (r.get("metrics") or {}).get(key) or {}
            if m.get("score") is not None:
                scores.append(float(m["score"]))
                passes.append(bool(m.get("passed")))
        summary[f"{key}_mean"] = round(sum(scores) / len(scores), 4) if scores else None
        summary[f"{key}_pass_rate"] = (
            round(sum(passes) / len(passes), 4) if passes else None
        )
    all_pass = [
        all(((r.get("metrics") or {}).get(k) or {}).get("passed") for k in METRIC_KEYS)
        for r in answered
    ]
    summary["p0_all_pass_rate"] = (
        round(sum(all_pass) / len(all_pass), 4) if all_pass else None
    )
    return summary


def compare(cur: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    base_by = {r["question_id"]: r for r in base.get("per_question", [])}
    rows: list[dict[str, Any]] = []
    for r in cur.get("per_question", []):
        b = base_by.get(r["question_id"])
        if not b:
            continue
        row: dict[str, Any] = {"question_id": r["question_id"]}
        for key in METRIC_KEYS:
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
    for key in METRIC_KEYS:
        deltas = [r[f"{key}_delta"] for r in rows if r[f"{key}_delta"] is not None]
        out[f"{key}_mean_delta"] = round(sum(deltas) / len(deltas), 4) if deltas else None
        out[f"{key}_improved"] = sum(1 for d in deltas if d > 0)
        out[f"{key}_degraded"] = sum(1 for d in deltas if d < 0)
    out["per_question"] = rows
    return out


def build_self_test_cases(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """零网络自检用例：一个达标样本、一个名词堆砌、一个空回答。"""
    ids = {r.get("question_id") for r in dataset}
    if "s0_003" not in ids:
        return []

    good = (
        "结论：四种方案的核心差异在数据量、算力成本、效果上限、合规性和适用场景，"
        "数据少先用 RAG，数据过千要风格稳定选 LoRA。\n"
        "1. 数据量：Prompt 与 RAG 无需训练数据，LoRA 一般需 1k 以上，全参微调需万级。\n"
        "2. 算力成本：RAG 只需推理成本，LoRA 单卡可跑，全参微调要多卡，时间成本最高。\n"
        "3. 效果上限：全参微调上限最高但易灾难性遗忘，LoRA 接近且更稳，RAG 受检索质量限制。\n"
        "4. 合规性：数据不出域场景必须私有化部署 LoRA 或本地 RAG。\n"
        "5. 适用场景：冷启动选 RAG；要风格统一选 LoRA。\n"
        "综上给出决策树：数据少且要快速上线选 RAG，数据过千要稳定风格选 LoRA。"
    )
    dump_words = ["LoRA", "RAG", "Prompt", "全参", "SFT", "DPO", "PPO", "KTO", "GRPO", "RLHF"]
    dump = "\n".join(f"{i}. {w}" for i, w in enumerate(dump_words, 1))

    return [
        {"question_id": "s0_003", "name": "达标样本", "answer": good, "expect_all_pass": True},
        {"question_id": "s0_003", "name": "名词堆砌", "answer": dump, "expect_all_pass": False},
        {"question_id": "s0_003", "name": "空回答", "answer": "", "expect_all_pass": False},
    ]


def run_self_test(dataset: list[dict[str, Any]], spec: dict[str, Any], metrics: dict[str, Any]) -> int:
    cases = build_self_test_cases(dataset)
    if not cases:
        print("[SELF-TEST] 数据集里找不到 s0_003，无法自检")
        return 1

    by_id = {r["question_id"]: r for r in dataset}
    print("[SELF-TEST] 零网络验证三指标管线")
    all_ok = True
    for t in cases:
        item = by_id[t["question_id"]]
        res = evaluate_one(
            metrics,
            item["prompt"],
            t["answer"],
            item.get("reference_answer"),
            t["question_id"],
            item.get("question_type"),
            spec,
        )
        all_pass = all(res[k]["passed"] for k in METRIC_KEYS)
        ok = all_pass == t["expect_all_pass"]
        all_ok = all_ok and ok
        flag = "PASS" if ok else "FAIL"
        detail = " ".join(f"{k}={res[k]['score']}" for k in METRIC_KEYS)
        print(f"  {flag} [{t['name']}] {detail}")
    print(f"[SELF-TEST] {'全部符合预期' if all_ok else '存在不符合预期的用例'}")
    return 0 if all_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="P0 三指标批量评测（内容覆盖/结构范式/指令遵循，零 LLM 成本）")
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--model-alias", type=str, default="baseline_v1")
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None, help="本次运行标签，如 base / sft_v1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--coverage-threshold", type=float, default=0.7)
    ap.add_argument("--structure-threshold", type=float, default=0.6)
    ap.add_argument("--instruction-threshold", type=float, default=0.8)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--compare", type=Path, default=None, help="与基线报告对比，输出逐题 Δ")
    ap.add_argument("--self-test", action="store_true", help="零网络自检：只验证三指标管线")
    args = ap.parse_args()

    spec = load_spec(args.spec)
    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]

    metrics = build_p0_metrics(
        spec,
        coverage_threshold=args.coverage_threshold,
        structure_threshold=args.structure_threshold,
        instruction_threshold=args.instruction_threshold,
    )

    if args.self_test:
        sys.exit(run_self_test(dataset, spec, metrics))

    model_cli, model_label = make_model(args)
    tag = args.tag or re.sub(r"[^A-Za-z0-9_\-]", "_", model_label)[:30]
    print(f"[INFO] 被测模型: {model_label}  标签: {tag}")
    print(f"[INFO] 数据集: {args.dataset.name}，共 {len(dataset)} 题")
    print("[INFO] 指标: 内容覆盖 / 结构范式 / 指令遵循（全部零 LLM 成本）")
    print("-" * 76)

    per_question: list[dict[str, Any]] = []
    with model_cli:
        for item in tqdm(dataset, desc="P0 评测进度", ncols=100, unit="题"):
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
                            k: {"score": None, "passed": False, "breakdown": {}}
                            for k in METRIC_KEYS
                        },
                    }
                )
                continue

            res = evaluate_one(
                metrics,
                prompt,
                answer,
                item.get("reference_answer"),
                qid,
                item.get("question_type"),
                spec,
            )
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

    summary = summarize(per_question)
    report: dict[str, Any] = {
        "report_id": f"p0_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "P0",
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
            base_report = json.load(f)
        report["comparison"] = compare(report, base_report)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{report['report_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 76)
    print("📊 P0 评测摘要")
    print("=" * 76)
    for k, v in summary.items():
        print(f"  {k:28s} -> {v}")
    print("-" * 76)
    for r in per_question:
        if r.get("error_type"):
            print(f"  ⚙️ {r['question_id']:8s} 基础设施失败: {str(r.get('error', ''))[:60]}")
            continue
        m = r["metrics"]
        flag = "✅" if all(m[k]["passed"] for k in METRIC_KEYS) else "❌"
        cov = m["coverage"]["breakdown"]
        print(
            f"  {flag} {r['question_id']:8s} "
            f"覆盖={m['coverage']['score']:.2f}"
            f"({cov.get('must_hit')}/{cov.get('must_total')}) "
            f"结构={m['structure']['score']:.2f} "
            f"指令={m['instructions']['score']:.2f}"
        )

    if "comparison" in report:
        cmp = report["comparison"]
        print("-" * 76)
        print(f"🆚 与基线对比（配对 {cmp['n_pairs']} 题）")
        for key in METRIC_KEYS:
            print(
                f"  {key:12s} Δ均值={cmp[f'{key}_mean_delta']:+.3f} "
                f"改善{cmp[f'{key}_improved']} 退化{cmp[f'{key}_degraded']}"
            )
        for row in cmp["per_question"]:
            parts = []
            for key in METRIC_KEYS:
                d = row[f"{key}_delta"]
                parts.append(f"{key}={d:+.2f}" if d is not None else f"{key}=NA")
            print(f"    {row['question_id']:8s} " + " ".join(parts))

    print("-" * 76)
    print(f"[DONE] 报告已保存: {out_path}")


if __name__ == "__main__":
    main()
