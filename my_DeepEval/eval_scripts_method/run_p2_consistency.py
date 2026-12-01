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

from metrics.p2_consistency import (  # noqa: E402
    PARTIAL_MIN,
    consistency_verdict,
    hit_stability,
    score_stability,
    self_consistency,
)
from models.model_client import ModelClient, ModelConfig  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset.jsonl"
DEFAULT_P0_SPEC = PROJECT_ROOT / "data" / "benchmark" / "p0_spec.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_case_spec(spec_path: Path, item: dict[str, Any]) -> dict[str, Any]:
    """优先用 p0_rule_metrics 的合并逻辑；spec 缺失时退化为空（只跑一致性）。"""
    try:
        from metrics.p0_rule_metrics import build_case_spec, load_spec

        spec = load_spec(spec_path)
        return build_case_spec(
            spec,
            item.get("question_id", ""),
            item.get("question_type"),
            item.get("reference_answer"),
        )
    except Exception:
        return {}


def must_groups(case_spec: dict[str, Any]) -> list[list[str]]:
    return [g for g in (case_spec.get("must") or []) if g]


def hit_labels(answer: str, groups: list[list[str]]) -> set[str]:
    low = re.sub(r"\s+", "", (answer or "").lower())
    labels: set[str] = set()
    for idx, group in enumerate(groups):
        if any(str(alt).lower() in low for alt in group if str(alt).strip()):
            labels.add(f"{idx}:{group[0]}")
    return labels


def coverage_score(answer: str, groups: list[list[str]]) -> float | None:
    if not groups:
        return None
    low = re.sub(r"\s+", "", (answer or "").lower())
    hits = sum(
        1 for group in groups if any(str(alt).lower() in low for alt in group if str(alt).strip())
    )
    return round(hits / len(groups), 4)


def make_model(args: argparse.Namespace) -> tuple[ModelClient, str]:
    if args.base_url:
        cfg = ModelConfig(
            provider="local_api",
            base_url=args.base_url,
            model_name=args.model_name or "default",
            api_key=args.api_key or "EMPTY",
            temperature=args.temperature,
            do_sample=args.temperature > 0,
            top_p=args.top_p,
        )
        return ModelClient(config=cfg), f"{args.model_name or 'local'}@{args.base_url}"
    cfg = ModelConfig.from_alias(args.model_alias)
    cfg.temperature = args.temperature
    cfg.do_sample = args.temperature > 0
    cfg.top_p = args.top_p
    return ModelClient(config=cfg), args.model_alias


def run_self_test() -> int:
    print("[SELF-TEST] 零网络验证 P2 一致性统计")
    stable = [
        "简单来说微调就是把通识毕业生送去岗位培训，主要解决风格统一和领域知识注入，例如酒店客服场景。",
        "简单来说微调就像把通识毕业生送去岗位培训，主要解决风格统一和领域知识注入，比如酒店客服场景。",
        "其实微调相当于给通识毕业生做岗位培训，核心是风格统一加领域知识注入，例如酒店客服机器人。",
    ]
    unstable = [
        "微调是参数更新过程，属于经验风险最小化。",
        "SLAM 解决定位与建图同时进行的问题。",
        "ROS2 采用 DDS 去中心化通信架构。",
    ]
    groups = [["微调"], ["风格"], ["领域知识"], ["客服"]]

    ok = True
    for name, answers, need in (("稳定组", stable, True), ("发散组", unstable, False)):
        cons = self_consistency(answers)
        std = score_stability([coverage_score(a, groups) for a in answers])
        hits = hit_stability([hit_labels(a, groups) for a in answers],
                             [f"{i}:{g[0]}" for i, g in enumerate(groups)])
        verdict = consistency_verdict(cons, std)
        # 只要求“稳定组明显高于阈值、发散组明显低于阈值”，不把具体分数写死
        good = (cons["pairwise_mean"] >= PARTIAL_MIN) == need
        ok = ok and good
        print(
            f"  {'PASS' if good else 'FAIL'} [{name}] "
            f"相似度={cons['pairwise_mean']} 结论={verdict} "
            f"稳定命中={hits['always_hit']}"
        )
    print(f"[SELF-TEST] {'全部符合预期' if ok else '存在不符合预期的用例'}")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 一致性/鲁棒性评测（同题多采样，零 LLM 成本）")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--p0-spec", type=Path, default=DEFAULT_P0_SPEC)
    ap.add_argument("--model-alias", type=str, default="baseline_v1")
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--model-name", type=str, default=None)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--samples", type=int, default=3, help="每题采样次数（>=2）")
    ap.add_argument("--temperature", type=float, default=0.7, help="采样温度，0 则退化为确定性")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    if args.samples < 2:
        print("[ERROR] --samples 至少为 2，否则无法计算一致性")
        sys.exit(2)

    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]

    model_cli, model_label = make_model(args)
    tag = args.tag or re.sub(r"[^A-Za-z0-9_\-]", "_", model_label)[:30]
    print(f"[INFO] 被测模型: {model_label}  标签: {tag}")
    print(f"[INFO] 每题采样 {args.samples} 次，temperature={args.temperature}, top_p={args.top_p}")
    print("-" * 78)

    per_question: list[dict[str, Any]] = []
    with model_cli:
        for item in tqdm(dataset, desc="P2 一致性评测", ncols=100, unit="题"):
            qid = item.get("question_id", "unknown")
            prompt = item["prompt"]
            case_spec = load_case_spec(args.p0_spec, item)
            groups = must_groups(case_spec)

            answers: list[str] = []
            errors: list[str] = []
            for _ in range(args.samples):
                try:
                    ans = (model_cli.chat(prompt) or "").strip()
                except Exception as e:
                    ans = ""
                    errors.append(f"{type(e).__name__}: {str(e)[:120]}")
                answers.append(ans)

            valid = [a for a in answers if a]
            if not valid:
                per_question.append(
                    {
                        "question_id": qid,
                        "question_type": item.get("question_type"),
                        "prompt": prompt,
                        "error_type": "infrastructure",
                        "error": errors[0] if errors else "全部采样为空",
                        "answers": answers,
                        "consistency": None,
                    }
                )
                continue

            cons = self_consistency(answers)
            cov_scores = [coverage_score(a, groups) for a in answers]
            cov_std = score_stability([c for c in cov_scores if c is not None])
            hits = hit_stability(
                [hit_labels(a, groups) for a in answers],
                [f"{i}:{g[0]}" for i, g in enumerate(groups)],
            )
            per_question.append(
                {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "difficulty": item.get("difficulty"),
                    "prompt": prompt,
                    "answers": answers,
                    "answer_chars": [len(a) for a in answers],
                    "consistency": cons,
                    "coverage_per_sample": cov_scores,
                    "coverage_stability": cov_std,
                    "hit_stability": hits,
                    "verdict": consistency_verdict(cons, cov_std),
                }
            )

    ok_rows = [r for r in per_question if r.get("consistency")]
    summary: dict[str, Any] = {
        "n_questions": len(per_question),
        "n_infra_failed": len(per_question) - len(ok_rows),
        "samples": args.samples,
        "temperature": args.temperature,
    }
    if ok_rows:
        means = [r["consistency"]["pairwise_mean"] for r in ok_rows]
        summary["consistency_mean"] = round(sum(means) / len(means), 4)
        summary["consistency_min"] = round(min(means), 4)
        summary["unstable_questions"] = [r["question_id"] for r in ok_rows
                                         if r["consistency"]["pairwise_mean"] < 0.4]
        uniq_cov = [r["coverage_stability"]["std"] for r in ok_rows
                    if r["coverage_stability"]["std"] is not None]
        summary["coverage_std_mean"] = (
            round(sum(uniq_cov) / len(uniq_cov), 4) if uniq_cov else None
        )
        always_total = sum(len(r["hit_stability"]["always_hit"]) for r in ok_rows)
        sometimes_total = sum(len(r["hit_stability"]["sometimes_hit"]) for r in ok_rows)
        summary["always_hit_items"] = always_total
        summary["sometimes_hit_items"] = sometimes_total
        summary["knowledge_stability"] = (
            round(always_total / (always_total + sometimes_total), 4)
            if (always_total + sometimes_total) else None
        )
        c = summary.get("consistency_mean") or 0
        summary["overall_verdict"] = (
            "行为稳定，可用于前后对比 🟢" if c >= 0.7
            else "行为中等稳定，结论需多采样确认 🟡" if c >= 0.4
            else "行为不稳定，单次采样结论不可信 🔴"
        )

    report = {
        "report_id": f"p2_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "P2-consistency",
        "model_label": model_label,
        "tag": tag,
        "dataset": str(args.dataset),
        "summary": summary,
        "per_question": per_question,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{report['report_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("📊 P2 一致性摘要")
    print("=" * 78)
    for k, v in summary.items():
        print(f"  {k:26s} -> {v}")
    print("-" * 78)
    for r in per_question:
        if r.get("error_type"):
            print(f"  ⚙️ {r['question_id']:8s} 基础设施失败: {str(r.get('error', ''))[:60]}")
            continue
        c = r["consistency"]
        print(
            f"  {r['question_id']:8s} 相似度={c['pairwise_mean']:.2f} "
            f"覆盖波动std={r['coverage_stability']['std']} "
            f"稳定命中={len(r['hit_stability']['always_hit'])}/"
            f"{len(r['hit_stability']['always_hit']) + len(r['hit_stability']['sometimes_hit'])} "
            f"{r['verdict']}"
        )
    print("-" * 78)
    print(f"[DONE] 报告已保存: {out_path}")


if __name__ == "__main__":
    main()
