from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ================================================================
# 从数据集反推 p0 spec（新题不用手写 rubric）
# 用法：先把题写进 jsonl（reference_answer 用"必须包含：1) ... ；2) ..."格式），
#       再跑本脚本生成 spec，run_p0_batch 用 --spec 指向生成出来的文件即可。
# 生成结果里的 groups 会打印出来，方便你顺手人工修几个词。
# ================================================================

DEFAULT_DATASET = PROJECT_ROOT / "data" / "benchmark" / "s0_dataset_v2.jsonl"
DEFAULT_BASE_SPEC = PROJECT_ROOT / "data" / "benchmark" / "p0_spec.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "benchmark" / "p0_spec_v2.json"

FALLBACK_TYPE_RULES: dict[str, dict[str, Any]] = {
    "concept_explanation": {
        "bullet_band": [0, 6],
        "expects_conclusion_front": None,
        "paradigm_patterns": ["(类比|就像|相当于|打个比方|好比)", "(场景|客服|质检|陪护|机器人|业务)"],
        "weights": {"bullets": 0.2, "hierarchy": 0.15, "conclusion": 0.1, "paradigm": 0.55},
    },
    "comparison": {
        "bullet_band": [3, 12],
        "expects_conclusion_front": True,
        "paradigm_patterns": ["(对比|维度|区别|差异)", "(选型|建议|结论)"],
        "weights": {"bullets": 0.3, "hierarchy": 0.2, "conclusion": 0.2, "paradigm": 0.3},
    },
    "project_design": {
        "bullet_band": [4, 20],
        "expects_conclusion_front": True,
        "paradigm_patterns": ["(模块|分层|层次|架构)", "(输入|输出|数据流)"],
        "weights": {"bullets": 0.35, "hierarchy": 0.25, "conclusion": 0.1, "paradigm": 0.3},
    },
    "troubleshoot": {
        "bullet_band": [3, 15],
        "expects_conclusion_front": True,
        "paradigm_patterns": ["(优先级|先|第一步|Step\\s*1|从.{0,6}到)", "(验证|指标|排查|确认)"],
        "weights": {"bullets": 0.3, "hierarchy": 0.2, "conclusion": 0.15, "paradigm": 0.35},
    },
}

# 清单主体到哪为止：遇到这些尾句就不再算 checklist
TAIL_CUT = re.compile(r"(?:禁止|最后给出|必须说明|字数\s*\d)")

# 1) 2) / 一、二、 这类编号分隔符（前置空格保证开头的 “1)” 也能被切到）
NUM_MARK = re.compile(r"(?:^|[。；;\s])\s*\d{1,2}\s*[)）.、]\s*")

SEMI = re.compile(r"[；;]")
DUNHAO = re.compile(r"、")


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_reference(reference: str) -> list[str]:
    """把 reference_answer 拆成 checklist。

    顺序很重要：先削引导语、再砍尾句，然后按"编号 > 分号 > 顿号"逐级降级，
    这样“1) … ；2) …”、“A、B、C”、“只有一句话”三种写法都能拆出合理条数。
    """
    text = (reference or "").strip()
    if not text:
        return []
    body = text
    # 削引导语：取第一个冒号之后的内容（冒号太靠后就说明没有引导语）
    lead = re.match(r"^[^：:]{0,40}[：:]", body)
    if lead:
        body = body[lead.end() :]
    # 砍尾句：“禁止/最后给出/必须说明/字数150字以上”都不属于 checklist
    body = TAIL_CUT.split(body)[0]

    parts: list[str] = []
    for sep in (NUM_MARK, SEMI, DUNHAO):
        raw = sep.split(" " + body) if sep is NUM_MARK else sep.split(body)
        parts = [p.strip(" 。，,、") for p in raw if len(p.strip(" 。，,、")) >= 3]
        if len(parts) >= 2:
            break
    return parts


def to_group(part: str) -> list[str]:
    alts: list[str] = []
    for cand in re.split(r"[，,、（()）。]", part):
        cand = cand.strip()
        if 2 <= len(cand) <= 12 and cand not in alts:
            alts.append(cand.lower())
    return (alts or [part[:8].lower()])[:4]


def derive_instructions(prompt: str, reference: str) -> dict[str, Any]:
    instr: dict[str, Any] = {}
    text = f"{prompt or ''} {reference or ''}"
    m = re.search(r"字数\s*(\d+)\s*字以上", text) or re.search(r"(\d+)\s*字以上", text)
    if m:
        instr["min_chars"] = int(m.group(1))
    m = re.search(r"至少\s*(?:举|包含|覆盖|列出|给出)?\s*(\d+)\s*(?:个|条|项|种)", text)
    if m:
        instr["min_enumerated_items"] = int(m.group(1))
    m = re.search(r"数量\s*[≥>=]+\s*(\d+)", text) or re.search(r"分\s*(\d+)\s*个(?:模块|层|方面)", text)
    if m:
        instr["min_enumerated_items"] = max(instr.get("min_enumerated_items", 0), int(m.group(1)))
    if "禁止堆砌名词" in text:
        instr["forbid_term_dump"] = True
    if re.search(r"(选型结论|给出明确结论|最后给出)", text):
        instr["requires_conclusion"] = True
    if re.search(r"(按优先级|优先级从高到低|从低到高|先易后难|排查顺序)", text):
        instr["requires_priority_order"] = True
    if "输入输出" in text or "输入是什么" in text:
        instr["require_io_per_module"] = True
        instr.setdefault("io_min", 4)
    return instr


def main() -> None:
    ap = argparse.ArgumentParser(description="从数据集反推 p0 spec")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--base-spec", type=Path, default=DEFAULT_BASE_SPEC, help="题型规则来源（可选）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    dataset = load_dataset(args.dataset)
    type_rules = dict(FALLBACK_TYPE_RULES)
    if args.base_spec.exists():
        with open(args.base_spec, "r", encoding="utf-8") as f:
            base = json.load(f)
        type_rules.update(base.get("type_rules") or {})

    questions: dict[str, Any] = {}
    derived_report: list[str] = []
    for row in dataset:
        qid = row.get("question_id")
        if not qid:
            continue
        parts = split_reference(row.get("reference_answer", ""))
        must = [to_group(p) for p in parts][:6]
        if not must:
            derived_report.append(f"  ⚠️ {qid} 没有拆出任何 checklist，coverage 会退化为 1.0")
            continue
        instr = derive_instructions(row.get("prompt", ""), row.get("reference_answer", ""))
        questions[qid] = {"must": must, "should": [], "instructions": instr}
        derived_report.append(
            f"  {qid} [{row.get('question_type')}] must={len(must)} instr={list(instr)}"
        )

    missing_types = sorted({r.get("question_type") for r in dataset} - set(type_rules))
    out = {
        "version": f"p0-v2-derived-{datetime.now().strftime('%Y%m%d')}",
        "generated_from": str(args.dataset),
        "type_rules": type_rules,
        "questions": questions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    if not args.quiet:
        print(f"[INFO] 数据集 {args.dataset.name}: {len(dataset)} 题")
        print(f"[INFO] 生成题目 {len(questions)} 条 / 题型规则 {len(type_rules)} 类")
        for line in derived_report:
            print(line)
        if missing_types:
            print(f"[WARN] 这些题型没有结构规则，结构指标会退化为默认区间: {missing_types}")
    print(f"[DONE] spec 已写出: {args.out}")
    print(
        "下一步：\n"
        f"  python eval_scripts_method/run_p0_batch.py --dataset {args.dataset} --spec {args.out} --tag base"
    )


if __name__ == "__main__":
    main()
