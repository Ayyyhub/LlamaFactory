"""
learn_02_testcase_demo.py —— deepeval 三层抽象模型 · 第 1 层：TestCase（统一数据形状）

学习目标：
  1. 一条评测样本"最少"要装什么字段？（必填 vs 可选）
  2. 为什么用类不用 dict？字段名拼错时会发生什么？
  3. 为什么你 _SimpleTestCase 的字段名和 deepeval 一模一样？

对照物：
  你的:      _SimpleTestCase  → metrics/s0_standard_metric.py:122-128
  deepeval:  LLMTestCase      → deepeval/test_case/llm_test_case.py:352
  deepeval:  SingleTurnParams → deepeval/test_case/llm_test_case.py:181（字段全集）

本文件不需要 API Key，纯本地运行（import deepeval 需要几秒，正常）。
"""

from deepeval.test_case import LLMTestCase, SingleTurnParams


# ======================================================================
# 第 1 部分：你自己的 _SimpleTestCase（原样复刻，不改一个字）
# ======================================================================
class MyTestCase:
    def __init__(self, question, answer, reference=None, retrieval_context=None):
        # 问题
        self.input = question
        # 回答
        self.actual_output = answer
        # 参考答案
        self.expected_output = reference
        # 检索上下文
        self.retrieval_context = retrieval_context or []


# ======================================================================
# 实验 1：一条样本装什么？三种形态
# ======================================================================
print("=" * 72)
print("实验 1：样本的三种形态（最小 / 标准 / RAG）")
print("=" * 72)

minimal = MyTestCase(question="SLAM 是什么？", answer="SLAM 是同步定位与建图。")

standard = MyTestCase(
    question="SLAM 是什么？",
    answer="SLAM 是同步定位与建图。",
    reference="SLAM 核心是定位+建图，是移动机器人自主导航的基础。",
)

rag = MyTestCase(
    question="SLAM 是什么？",
    answer="……",
    retrieval_context=["[文档1] SLAM 是…", "[文档2] 定位与建图…"],
)

for label, case in [("最小版", minimal), ("标准版", standard), ("RAG版", rag)]:
    print(f"[{label}]")
    print(f"    input             = {case.input!r}")
    print(f"    actual_output     = {case.actual_output!r}")
    print(f"    expected_output   = {case.expected_output!r}")
    print(f"    retrieval_context = {case.retrieval_context!r}")

print()
print("观察：缺省字段安静地变成 None / []，没有报错——容器的宽容。")
print("你的 S0 用的是『标准版』（题目+回答+参考答案）；RAG 版你永远用不到。")


# ======================================================================
# 实验 2：deepeval 的 LLMTestCase —— 必填规则（fail loudly）
# ======================================================================
print()
print("=" * 72)
print("实验 2：LLMTestCase 的必填规则")
print("=" * 72)

dp_case = LLMTestCase(
    input="SLAM 是什么？",
    actual_output="SLAM 是同步定位与建图。",
    expected_output="SLAM 核心是定位+建图。",
)
print(f"正常构造成功：input={dp_case.input!r}")

only_input = LLMTestCase(input="SLAM 是什么？")
print(f"只给 input 也能构造：actual_output={only_input.actual_output!r}（可选，默认 None）")

try:
    LLMTestCase()
except Exception as e:
    print(f"什么都不给 → {type(e).__name__} 当场拦截（pydantic 构造校验）")
    print(f"   报错原文：{str(e).splitlines()[0]}")

print()
print("对照表（字段名一字不差）：")
for field in ["input", "actual_output", "expected_output", "retrieval_context"]:
    mine = str(getattr(minimal, field, "<无此字段>"))[:26]
    theirs = str(getattr(dp_case, field, "<无此字段>"))[:26]
    print(f"    {field:<18} 你的={mine!r} | deepeval={theirs!r}")


# ======================================================================
# 实验 3：为什么用类不用 dict？—— 拼错字段名的两种命运
# ======================================================================
print()
print("=" * 72)
print("实验 3：字段名拼错，dict 静默 vs 类当场爆炸")
print("=" * 72)

case_dict = {"input": "SLAM 是什么？", "actual_output": "SLAM 是同步定位与建图。"}

silent = case_dict.get("actual_ouput")   # 故意拼错：少了个 t
print(f"dict.get('actual_ouput') 拼错 → {silent!r}")
print("    ↑ 不报错！这个 None 会一路漂到评分环节，变成'玄学低分'")

try:
    minimal.actual_ouput                 # 故意拼错
except AttributeError as e:
    print(f"对象.actual_ouput 拼错 → {type(e).__name__} 当场爆")
    print(f"   {e}")

tolerant = getattr(minimal, "expected_output", None)
print(f"getattr(case, 'expected_output', None) → {tolerant!r}（主动宽容，你项目的写法）")
print()
print("结论：字段名 = 契约。类让错误当场爆，dict 让错误静默漂走；")
print("      getattr(名, 默认值) 则是『明确地选择宽容』。")


# ======================================================================
# 实验 4：字段全集 —— 哪些字段可以进 evaluation_params
# ======================================================================
print()
print("=" * 72)
print("实验 4：SingleTurnParams 字段全集（4.x 新名）")
print("=" * 72)
for p in SingleTurnParams:
    print(f"    {p.name:<22} → {p.value}")

print()
print("注意：learn_01 里用的旧名 LLMTestCaseParams 在 4.2.8 已弃用（用了会发警告），")
print("新名就是上面这个 SingleTurnParams——这就是'版本漂移'的现场标本。")
print()
print("你的 4 个字段（input/actual_output/expected_output/retrieval_context）")
print("正好是全集前 4 个，一字不差——这不是巧合：")
print("run_s0_batch.py L281 的 case = build_test_case(...) 产出的同一个对象，")
print("既能喂你的手写 InterviewStandardMetric，又能直接喂 deepeval 的 relevancy/toxicity。")
print("层 1 统一了数据形状 → 数据可以跨指标复用。")


# ======================================================================
# 通关自测（答不出来就回炉，别急着往下走）
# ======================================================================
print()
print("=" * 72)
print("通关自测")
print("=" * 72)
print("Q1: 一条样本最少要几个字段？你的项目实际用了哪几个？")
print("Q2: retrieval_context 什么时候必须传？（提示：看指标会不会读它）")
print("Q3: _SimpleTestCase 的字段名换成 question/answer/reference 会失去什么？")