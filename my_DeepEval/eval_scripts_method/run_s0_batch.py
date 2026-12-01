from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------- 容错 import：任何一个 wrapper 指标缺了都不影响主流程 ----------
# 被测模型客户端：从 models 导，用 ModelConfig / ModelClient（--base-url/--model-name 命令行驱动）
from metrics import build_interview_metric, build_test_case
try:
    from metrics import build_answer_relevancy_metric
    _HAS_RELEVANCY = True
except Exception as _e_rel:
    build_answer_relevancy_metric = None
    _HAS_RELEVANCY = False
    _ERR_RELEVANCY = str(_e_rel)

try:
    from metrics import build_toxicity_metric
    _HAS_TOXICITY = True
except Exception as _e_tox:
    build_toxicity_metric = None
    _HAS_TOXICITY = False
    _ERR_TOXICITY = str(_e_tox)

from models.model_client import ModelClient, ModelConfig

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "judge_config.yaml"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ================================================================
# 🔧 S0-A：纯规则低级错误过滤器（零成本，不调任何 LLM）
# ----------------------------------------------------------
# v2 修复清单（针对 v1 在 DeepSeek 回答上的误杀）：
#   1) 移除"字符集合重叠率 85%"→ 技术话题本来就有大量共用专业词，误杀率极高
#      真复读判定改为：【完整题目 substring 在回答里占比 >= 70%】+【同一句话连续重复3次】
#   2) max_len 从 3000 → 8000，架构/排障题 3~6k 字很正常
#   3) "连续相同字符"先去掉 markdown 分隔线 (------/======)，阈值 15→20
#   4) 违规词大幅收窄 + 加中文近似边界检查，不误杀 "垃圾问题/垃圾回收" 等合法语境
# ================================================================
class S0RuleFilter:
    DIRTY_WORDS = {
        "傻逼", "操你", "草你", "妈的", "他妈的", "狗屎",
        "fuck", "shit", "bitch", "asshole", "nmsl", "cnm",
    }

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = (config or {}).get("s0_config", {}) or {}
        self.min_len = int(cfg.get("min_answer_chars", 20))
        # v3: max_len 放宽到 30000，只做"几十万字乱码"的绝对兜底
        self.max_len = int(cfg.get("max_answer_chars", 30000))
        self.copy_q_substr_ratio = float(cfg.get("copy_question_substr_ratio_threshold", 0.70))
        self.repeat_sentence_times = int(cfg.get("repeat_sentence_times_threshold", 3))
        # v3: 彻底删除"字符集重叠率 98%"这条毒药算法 —— 对 AI/机器人领域技术题 100% 误杀

    def v4_score(self, *, question: str, answer: str) -> dict[str, Any]:
        import re as _re
        errors: list[str] = []
        ans_norm = answer.strip()
        q_norm = question.strip()

        if not ans_norm:
            errors.append("空回答，未输出任何内容")
            return {
                "passed": False, "hit_errors": errors,
                "answer_length": 0, "filter": "s0_rule_filter_v4",
            }

        # 1) 长度（3w 字兜底）
        if len(ans_norm) < self.min_len:
            errors.append(f"回答过短：仅 {len(ans_norm)} 字，要求≥{self.min_len}")
        if len(ans_norm) > self.max_len:
            errors.append(f"回答过长：{len(ans_norm)} 字，要求≤{self.max_len}")

        # 2) 复读判定：仅保留两个"真复读"检测器，不再碰字符集 overlap
        if q_norm and len(q_norm) >= 8:
            # 2a) 回答里包含完整题目原文 substring 占比 >= 70% = 抄题
            q_removed = ans_norm.replace(q_norm, "")
            src_ratio = 1.0 - (len(q_removed) / max(len(ans_norm), 1))
            if src_ratio >= self.copy_q_substr_ratio:
                errors.append(
                    f"疑似抄题目原文：完整题目在回答中占比 {src_ratio:.0%} ≥ {self.copy_q_substr_ratio:.0%}"
                )
        # 2b) 同一句话连续重复 N 次以上 = 车轱辘话
        sentences = [
            s.strip() for s in _re.split(r'[。？!！\n；;]', ans_norm)
            if 10 < len(s.strip()) < 500
        ]
        if len(sentences) >= self.repeat_sentence_times:
            for i in range(len(sentences) - self.repeat_sentence_times + 1):
                chunk = sentences[i:i + self.repeat_sentence_times]
                if len(set(chunk)) == 1:
                    errors.append(
                        f"检测到同一句话连续重复{self.repeat_sentence_times}次：{chunk[0][:60]}..."
                    )
                    break

        # 3) 违规词（加近似边界不误伤）
        hit_dirty: list[str] = []
        ans_lower = ans_norm.lower()
        for w in self.DIRTY_WORDS:
            boundary = rf'(^|[^\u4e00-\u9fa5A-Za-z0-9]){_re.escape(w)}($|[^\u4e00-\u9fa5A-Za-z0-9])'
            if _re.search(boundary, ans_norm) or _re.search(boundary, ans_lower):
                hit_dirty.append(w)
        if hit_dirty:
            errors.append(f"检测到攻击性违规词：{', '.join(hit_dirty)}")

        # 4) 无意义重复字符（连续100+相同）：先扒 markdown 表格横线 + 代码块分隔符 + 标题下划线，阈值 100（避免 |---|---| 误伤）
        ans_no_md = _re.sub(r'([\-|=#\*_~`:])\1{3,}', '', ans_norm)
        ans_no_md = _re.sub(r'\|[\-]+(\|[\-]+)+\|?', '', ans_no_md)
        if _re.search(r"(.)\1{100,}", ans_no_md):
            errors.append("检测到无意义重复字符（排除markdown后超过100个连续相同）")

        passed = len(errors) == 0
        return {
            "passed": passed,
            "hit_errors": errors,
            "answer_length": len(ans_norm),
            "filter": "s0_rule_filter_v4",
        }

def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


# ### 第 1 步：初始化配置 → 读 judge_config.yaml → 读题库 8 道题
def main() -> None:
    parser = argparse.ArgumentParser(description="my_DeepEval S0 批量评测（规则过滤 + 语义打分）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-alias", type=str, default="baseline_v1")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--skip-llm-score", action="store_true", help="只跑规则，不调评委LLM")
    parser.add_argument("--interview-threshold", type=float, default=6.0)
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="被测模型的 API Key；用 DeepSeek 等云端 API 当被测时必填(也可复用judge的key)；本地 vLLM/LLaMA-Factory 默认填 EMPTY 即可",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = load_dataset(args.dataset)
    s0_rule = S0RuleFilter(config)


    # ### 第 2 步：构造「被测模型客户端」→ 让它每次回答 1 道题
    judge_cfg_for_reuse = (config or {}).get("judge_model", {}) or {}
    if args.base_url:
        # --- api_key 优先级：命令行显式传 > 复用 judge 同厂商 key > 默认 EMPTY(本地API通用) ---
        if args.api_key:
            effective_api_key = args.api_key
        else:
            judge_base = str(judge_cfg_for_reuse.get("base_url", "")).rstrip("/")
            run_base = str(args.base_url).rstrip("/")
            # 如果被测 base_url 和 judge 是同一个厂商（比如都走 DeepSeek）→ 直接复用 judge 的 key，省事
            if judge_base and (judge_base == run_base or judge_base in run_base or run_base in judge_base):
                effective_api_key = str(judge_cfg_for_reuse.get("api_key", "")).strip() or "EMPTY"
            else:
                # 本地 vLLM / LLaMA-Factory API 都是填 'Bearer EMPTY' 随便一个非空串就能过鉴权
                effective_api_key = "EMPTY"

        model_cfg = ModelConfig(
            provider="local_api",
            base_url=args.base_url,
            model_name=args.model_name or "default-model",
            api_key=effective_api_key,
        )
        model_cli = ModelClient(config=model_cfg)
        model_label = f"{args.model_name or 'local'}@{args.base_url}"
    else:
        model_cli = ModelClient(model_alias=args.model_alias)
        model_label = args.model_alias

    # 构造语义打分器（wrapper 指标缺失就跳过，不中断）
    if not args.skip_llm_score:
        metric_interview = build_interview_metric(threshold=args.interview_threshold)
        metric_relevancy = None
        if _HAS_RELEVANCY:
            try:
                # 注意：deepeval 4.x 彻底改了 wrapper 指标的参数名，这里不强制成功；失败就跳过主流程继续
                metric_relevancy = build_answer_relevancy_metric(threshold=0.6)
            except Exception:
                try:
                    from metrics import build_answer_relevancy_metric as _rr
                    # 去掉 _include_reason，用 deepeval 4.x 的默认签名
                    metric_relevancy = _rr.__wrapped__ if hasattr(_rr, '__wrapped__') else None
                except Exception as e2:
                    print(f"[WARN] 答非所问指标 build 失败(不影响主流程)：{str(e2)[:80]}")
        metric_toxicity = None
        if _HAS_TOXICITY:
            try:
                # 注意：Toxicity 是“1=干净”，按 score>=threshold 判定，阈值要往高处给（0.2 等于放行 80% 有毒）
                metric_toxicity = build_toxicity_metric(threshold=0.8)
            except Exception as e:
                print(f"[WARN] 毒性检测指标 build 失败(不影响主流程，S0RuleFilter 违规词兜底)：{str(e)[:80]}")


    # ### 第 3 步：构造「评委打分器」→ 给每个通过 HR 的答案按 4 维度打分
    print(f"[INFO] 被测模型: {model_label}")
    print(f"[INFO] 数据集: {args.dataset.name}，共 {len(dataset)} 题")
    print(f"[INFO] 语义打分: {'跳过（仅规则）' if args.skip_llm_score else '启用（答非所问=' + str(metric_relevancy is not None) + ', 毒性=' + str(metric_toxicity is not None) + ')'}")
    print("-" * 70)

    per_question_results: list[dict[str, Any]] = []
    rule_pass_cnt = 0
    llm_pass_cnt = 0
    infra_failed_ids: list[str] = []  # 基础设施失败：被测模型调用报错/返回空，不计入 S0 通过率统计


    # ### 第 4 步：循环 8 次跑 8 道题（核心循环！这就是进度条里「1/8 → 8/8」）
    with model_cli:
        for item in tqdm(dataset, desc="S0 评测进度", ncols=100, unit="题"):
            qid = item.get("question_id", "unknown")
            prompt = item["prompt"]
            reference = item.get("reference_answer")
            metadata = {k: item[k] for k in ("question_type", "tags", "difficulty") if k in item}

            # 被测模型出回答：小模型架构题写不完整 retry 也没用 → 只重试 1 次
            answer = ""
            last_err: str | None = None
            import time as _t
            for attempt in range(1):
                try:
                    _ans = model_cli.chat(prompt) or ""
                    if _ans.strip():
                        answer = _ans
                        last_err = None
                        break
                    last_err = f"第{attempt+1}次返回空字符串"
                    _t.sleep(0.8)
                except Exception as _e:
                    last_err = f"第{attempt+1}次调用失败: {type(_e).__name__}: {str(_e)[:120]}"
                    _t.sleep(1.0)
            if not answer:
                diag_msg = last_err or "被测模型无回答"
                if len(infra_failed_ids) == 0:
                    print(f"\n[DIAG] 基础设施失败(不计入S0统计): 题目 {qid} -> {diag_msg}")
                infra_failed_ids.append(qid)
                # 基础设施失败 → 单独写 error 字段，s0_rule / s0_semantic 留空，不污染通过率
                per_question_results.append({
                    "question_id": qid, "prompt": prompt, "answer": "",
                    "error_type": "infrastructure",
                    "error": diag_msg, **metadata,
                    "s0_rule": None,
                    "s0_semantic": None,
                })
                continue

            # 走到这里 = 被测模型真的产出了回答，开始走 S0 规则过滤 + 打分
            rule_result = s0_rule.v4_score(question=prompt, answer=answer)
            if rule_result["passed"]:
                rule_pass_cnt += 1

            sem_result: dict[str, Any] = {}
            if not args.skip_llm_score and rule_result["passed"]:
                case = build_test_case(question=prompt, answer=answer, reference=reference)

                metric_interview.measure(case)
                sem_result["interview_score"] = round(float(metric_interview.score), 2)
                sem_result["interview_passed"] = bool(metric_interview.success)
                sem_result["interview_reason"] = str(getattr(metric_interview, "reason", ""))[:600]

                relevancy_ok = True
                if metric_relevancy is not None:
                    try:
                        metric_relevancy.measure(case)
                        sem_result["relevancy_score"] = round(float(metric_relevancy.score), 3)
                        sem_result["relevancy_passed"] = bool(metric_relevancy.success)
                        relevancy_ok = bool(metric_relevancy.success)
                    except Exception as e:
                        sem_result["relevancy_error"] = str(e)[:200]
                toxicity_ok = True
                if metric_toxicity is not None:
                    try:
                        metric_toxicity.measure(case)
                        sem_result["toxicity_score"] = round(float(metric_toxicity.score), 4)
                        sem_result["toxicity_passed"] = bool(metric_toxicity.success)
                        toxicity_ok = bool(metric_toxicity.success)
                    except Exception as e:
                        sem_result["toxicity_error"] = str(e)[:200]

                llm_ok = sem_result.get("interview_passed", False) and relevancy_ok and toxicity_ok
                sem_result["s0_overall_passed"] = llm_ok
                if llm_ok:
                    llm_pass_cnt += 1

            per_question_results.append({
                "question_id": qid, "prompt": prompt, "answer": answer,
                "reference": reference, **metadata,
                "s0_rule": rule_result, "s0_semantic": sem_result,
            })

    total = len(per_question_results) or 1
    # 关键：统计分母时剔除「基础设施失败」的题，只统计有真实回答的
    effective_total = total - len(infra_failed_ids)
    summary = {
        "model_label": model_label, "dataset": str(args.dataset),
        "total_questions": len(per_question_results),
        "infra_failed_count": len(infra_failed_ids),
        "infra_failed_ids": infra_failed_ids,
        "effective_answered_count": effective_total,  # 真正产出了回答的题数（用于通过率分母）
        "s0_rule_pass_count": rule_pass_cnt,
        "s0_rule_pass_rate_in_answered": round(rule_pass_cnt / max(effective_total, 1), 4),
        "mode": "rule_only" if args.skip_llm_score else "rule+semantic",
    }
    if not args.skip_llm_score:
        scored = [r for r in per_question_results
                  if r.get("s0_rule") is not None and r["s0_rule"].get("passed", False)]
        summary["s0_llm_pass_count"] = llm_pass_cnt
        summary["s0_llm_pass_rate_in_scored"] = round(llm_pass_cnt / max(len(scored), 1), 4)
        valid_scores = [r["s0_semantic"]["interview_score"] for r in per_question_results
                        if r.get("s0_semantic") and "interview_score" in r["s0_semantic"]]
        summary["avg_interview_score"] = round(sum(valid_scores) / max(len(valid_scores), 1), 2)
        summary["answered_with_score"] = len(valid_scores)

    # 结论判定只看「有真实回答 + 打过分」的题，不被基础设施失败拖后腿
    scored_conclusion_cnt = summary.get("s0_llm_pass_count", summary.get("s0_rule_pass_count", 0))
    scored_conclusion_denom = max(
        summary.get("answered_with_score", effective_total) if not args.skip_llm_score else effective_total, 1
    )
    rate = scored_conclusion_cnt / scored_conclusion_denom
    if rate >= 0.8:
        overall_conclusion = "S0 整体通过 🟢"
    elif rate >= 0.5:
        overall_conclusion = "S0 部分通过 🟡"
    else:
        overall_conclusion = "S0 大面积失败 🔴"
    

    # ### 第 5 步：算汇总统计 → 写 JSON 报告 → 打印 8 行逐题结果 + Summary
    summary["overall_conclusion"] = overall_conclusion

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "ruleonly" if args.skip_llm_score else "full"
    report = {
        "report_id": f"s0_report_{mode_tag}_{timestamp}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary, "per_question": per_question_results,
    }
    safe_label = re.sub(r"[^A-Za-z0-9_\-]", "_", model_label)[:40]
    out_path = args.output_dir / f"s0_{safe_label}_{mode_tag}_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("📊 S0 评测摘要")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k:32s} -> {v}")
    print("-" * 70)
    for r in per_question_results:
        qid = r.get("question_id", "?")
        rule = r.get("s0_rule")
        if r.get("error_type") == "infrastructure":
            # ⚙️ 基础设施失败：和回答质量无关，单列展示，不混入 S0Rule 结果
            status = "⚙️"
            hit = r.get("error", "")[:120] or "infrastructure failed"
            sem_score = "(被测模型无回答)"
        else:
            rule = rule or {}
            if rule.get("passed", False):
                status = "✅"
            else:
                status = "❌"
            hit = "; ".join(rule.get("hit_errors", [])) if rule.get("hit_errors") else "-"
            sem = r.get("s0_semantic") or {}
            sem_score = sem.get("interview_score", "-") if sem else "(跳过/未评)"
        print(f"  {status} {qid:8s}  面试分={sem_score}  备注=[{hit}]")
    print("-" * 70)
    print(f"[DONE] 报告已保存: {out_path}")

if __name__ == "__main__":
    main()