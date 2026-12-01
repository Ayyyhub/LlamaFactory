r"""
learn_06_advanced_metrics_demo.py —— deepeval 进阶指标篇（4.2.8）：JevEval / DAGMetric / ArenaGEval

学习目标（三个"把打分权交给谁"的进阶答案）——
  1. JevEval     ：打分权交给「校准概率分类器 Jev」。评委不写文字，只回 P(true)/等级分布/选项分布，
                   score = Σ(w_i·v_i)/Σ(w_i) 是一条确定性公式，reason 也是确定性 verbalise（不联网）。
  2. DAGMetric   ：打分权交给「你画的决策树」。TaskNode 抽取 → Binary/NonBinary 判断节点路由 →
                   VerdictNode 叶子给分（score/10）或把打分权再转交给子指标（GEval）。规则能枚举就用它。
  3. ArenaGEval  ：不打绝对分，而是「几个回答同台竞技选 winner」。真名→假名匿名化 + 洗牌消除位置偏见，
                   compare() 跑多条 ArenaTestCase 统计胜场。它没有 score/threshold，只有 winner。

打分权让渡光谱（从"全交给规则"到"全交给评委"）：
    ExactMatch/PatternMatch --> DAGMetric --> JevEval --> GEval        （ArenaGEval 在这条线之外：它比的是"谁更好"）
    规则写死                  你画树+叶子给分   概率校准+固定公式   评委自由裁量

对照源码（D:/PyChram/Lib/site-packages/deepeval，动手前已逐个抽查签名）：
  metrics/jev_eval/jev_eval.py    JevEval.__init__(name/evaluation_params/questions/system_one_model/...)；无 model/criteria
  metrics/jev_eval/questions.py   Noul(statement,weight) / Score(question,levels 2~10) / Choice(question,options{name:credit|None})
  metrics/jev_eval/utils.py       value_from_answer + aggregate：score=Σwv/Σw；strict_mode 走 aggregate_strict（全过=1 否则=0）
  models/base_model.py            DeepEvalBaseSystemOneModel 抽象方法 = load_model/decide/a_decide/get_model_name
  models/system_one/schema.py     decide() 返回 (SystemOneAnswers{nouls,choices,scores}, cost)
  metrics/dag/nodes.py            TaskNode/BinaryJudgementNode/NonBinaryJudgementNode/VerdictNode；add_node()/add_verdict()
  metrics/dag/graph.py            DeepAcyclicGraph(root_nodes)：root 入度=0；>1 root 含 judgement 报错；DFS 检环
  metrics/dag/runner.py           叶子 VerdictNode：metric.score=node.score/10；include_reason 再调 1 次 MetricScoreReason
  metrics/arena_g_eval/*.py       ArenaGEval.measure()->winner；匿名化假名+洗牌；3 轮=Steps/Winner/RewrittenReason
  evaluate/compare.py             compare(test_cases, metric, ...)->Dict[str,int] 胜场；evaluate() 不收 arena metric

⚠ 本脚本用「0 成本假评委 + 假 Jev」，默认不联网、不花钱、不需要任何 API Key。
  为什么能这么学？JevEval 只跟 system_one_model.decide() 打交道，DAG/Arena 只跟 model.generate(schema=) 打交道，
  指标后面接真模型还是假模型，指标本身完全不管 —— 这就是分层的好处。评委调用次数全程计数打印佐证零联网。

运行（PowerShell 用分号，不要用 &&）：
  cd d:\LlamaFactory\my_DeepEval; python learn_06_advanced_metrics_demo.py
"""
from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Literal, Union, get_args, get_origin

PROJECT_ROOT = Path(__file__).resolve().parent

# ===== 第 0 步：两个 Windows 环境补丁（不是知识点，但不打就跑不起来） =====
# 1) 中文 Windows 控制台默认 GBK，deepeval 的富文本报告里有 emoji（🎉🏆❤），写不进去就
#    UnicodeEncodeError 直接崩。reconfigure 只改"编不出来的字符怎么办"，中文照常显示。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="backslashreplace")
    except Exception:
        pass

# 2) 这两行必须在 import deepeval 之前：一个关遥测，一个关"跑完问你要不要 deepeval inspect"
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_NO_INSPECT_PROMPT", "1")

from pydantic import BaseModel

from deepeval import evaluate
from deepeval.errors import MissingTestCaseParamsError
from deepeval.evaluate.compare import compare
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import ArenaGEval, DAGMetric, DeepAcyclicGraph, GEval, JevEval
from deepeval.metrics.dag import (
    BinaryJudgementNode,
    NonBinaryJudgementNode,
    TaskNode,
    VerdictNode,
)
from deepeval.metrics.dag.schema import (
    BinaryJudgementVerdict,
    MetricScoreReason,
    TaskNodeOutput,
)
from deepeval.metrics.arena_g_eval.schema import RewrittenReason, Steps as ArenaSteps, Winner
from deepeval.metrics.arena_g_eval.utils import FAKE_NAMES
from deepeval.metrics.g_eval.schema import ReasonScore
from deepeval.metrics.jev_eval import Choice, Noul, Score
from deepeval.models.base_model import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneAnswers,
)
from deepeval.test_case import ArenaTestCase, Contestant, LLMTestCase, SingleTurnParams

# 为了确保 compare() 收尾绝不联网上传 Confident AI（wrap_up_experiment 里 is_confident() 为真会 POST），
# 直接把 compare 模块内的 is_confident 名字换成恒 False。这是教学脚本的离线保险，不改动任何既有文件。
# 坑位：不能写 `import deepeval.evaluate.compare as _compare_mod`！deepeval/__init__.py 里有
#   `from .evaluate.evaluate import evaluate`，它把属性 deepeval.evaluate 从「包」重绑成了「函数」；
#   而 `import a.b.c as x` 走的是属性链 a -> .b -> .c，于是 getattr(函数, 'compare') 直接 ImportError。
#   反过来 `from deepeval.evaluate.compare import compare`（上面第 72 行）能成功，是因为它带 fromlist，
#   由导入系统直接返回叶子模块（走 sys.modules），不依赖被重绑的属性名。
# 所以这里从 sys.modules 取回 compare 函数所在的模块对象（它已被第 72 行导入），再改其中的 is_confident。
_compare_mod = sys.modules[compare.__module__]     # == deepeval.evaluate.compare
_compare_mod.is_confident = lambda: False

DELAY = 0.15         # 假评委每次"思考"耗时（秒）；只为让调用次数在计时上可见
LINE = "=" * 78
SUB = "-" * 78

# 全局调用计数：佐证"零真实 HTTP"。FakeJudge / FakeJev 每次被调都往这里记一笔。
GLOBAL_JUDGE_CALLS: list = []   # 每项 = schema 类名（LLM 评委路径）
GLOBAL_JEV_CALLS: list = []     # 每项 = 问题类型（System One 路径）


# ===== schema 感知 dummy 生成器：复用 learn_05 的思路（按类型注解递归造假值） =====
def make_dummy(annotation, verdict_pref: str = "yes", str_fill: str = "dummy reason", depth: int = 0):
    """按类型注解递归造假值（复用 learn_05 思路）：Literal 选 verdict、list 造 1 元素、嵌套模型递归。"""
    if depth > 4 or annotation is None or annotation is inspect.Parameter.empty:
        return str_fill
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:                                   # 动态 NonBinaryJudgementVerdict.verdict 就是 Literal
        opts = [getattr(a, "value", a) for a in args]
        return next((w for w in (verdict_pref, "yes") if w in opts), opts[0] if opts else str_fill)
    if origin is Union:                                     # Optional[str] / Union[str,list,dict]
        real = [a for a in args if a is not type(None)]
        return make_dummy(real[0], verdict_pref, str_fill, depth + 1) if real else None
    if origin in (list, set, tuple):
        return [make_dummy(args[0] if args else str, verdict_pref, str_fill, depth + 1)]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return dummy_model(annotation, verdict_pref, str_fill, depth + 1)
    if annotation is bool:
        return True
    if origin is dict:
        return {}
    return 0.9 if annotation in (int, float) else str_fill   # str 及其余标量都落到 str_fill


def dummy_model(schema, verdict_pref: str = "yes", str_fill: str = "dummy reason", depth: int = 0) -> dict:
    """把一个 pydantic 模型类变成一份"字段全填假值"的 dict（可直接 json.dumps 当评委回复）。"""
    return {
        name: make_dummy(field.annotation, verdict_pref, str_fill, depth)
        for name, field in schema.model_fields.items()
    }


# ===== 假评委 FakeJudge：DAG / Arena / GEval 都靠 pydantic schema 告诉评委"回什么形状" =====
class FakeJudge(DeepEvalBaseLLM):
    """0 成本假评委（schema 感知 + 路由表）。

    关键点：
      * generate/a_generate 必须显式收 schema=None，否则 base_model 的 TypeError 探针会导致双调用（learn_05 实验3）。
      * 按 schema 类名分桶造回复；DAG 的判断节点靠"路由表"决定走哪条分支，让同一棵树跑出两种结果。
      * Winner schema 必须从 prompt 文本里正则提取假名并返回其中之一，否则匿名映射 dummy_to_real_names[winner] 会 KeyError。
    """

    def __init__(
        self,
        delay: float = DELAY,
        binary_route_kw: str = "框架",       # Binary 判断节点的路由关键词：prompt 里有它 -> verdict=True
        nonbinary_pref: str = "adequate",    # NonBinary 判断节点优先选的档位（不在选项里就退回首选项）
        geval_score: float = 8.0,            # 子 GEval（ReasonScore）给的分（0~10），DAG 会 ÷10 归一化
    ):
        self.delay = delay
        self.binary_route_kw = binary_route_kw
        self.nonbinary_pref = nonbinary_pref
        self.geval_score = geval_score
        self.calls: list = []                # 本实例的 schema 类名序列
        self.prompts: list = []              # (schema 类名, prompt 文本) —— 用来实证匿名化

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return "FakeJudge(0成本)"

    # ---- 路由核心：按 schema 类名决定回什么 ----
    def _respond(self, prompt, schema) -> str:
        name = getattr(schema, "__name__", None) or "NO_SCHEMA"
        pstr = str(prompt)
        self.calls.append(name)
        GLOBAL_JUDGE_CALLS.append(name)
        self.prompts.append((name, pstr))

        if name == "TaskNodeOutput":
            # 抽取节点：回与任务匹配的简单要点串。故意用英文且不含"框架"，避免污染下游 Binary 路由。
            return json.dumps({"output": "point1: definition; point2: pipeline; point3: evaluation"},
                              ensure_ascii=False)

        if name == "BinaryJudgementVerdict":
            # 二选一判断节点：路由表——prompt（含 criteria + 用例 actual_output）里出现关键词就判 True。
            verdict = self.binary_route_kw in pstr
            return json.dumps({"verdict": verdict, "reason": f"route: kw={self.binary_route_kw!r} hit={verdict}"},
                              ensure_ascii=False)

        if name == "NonBinaryJudgementVerdict":
            # 多档判断节点：verdict 字段是动态 Literal，取路由表偏好，不在选项里就退回首选项。
            field = schema.model_fields["verdict"]
            options = [getattr(a, "value", a) for a in get_args(field.annotation)]
            pick = self.nonbinary_pref if self.nonbinary_pref in options else (options[0] if options else "ok")
            return json.dumps({"verdict": pick, "reason": f"route: pick={pick}"}, ensure_ascii=False)

        if name == "MetricScoreReason":
            # 叶子 VerdictNode 的评语（include_reason=True 时才会调）。短 ASCII 文本。
            return json.dumps({"reason": "leaf verdict reached; score assigned by node"}, ensure_ascii=False)

        if name == "ReasonScore":
            # 子 GEval 的打分（0~10）。DAG 走到挂 GEval 的叶子时，打分权就交给它。
            return json.dumps({"reason": "child GEval scored by fake judge", "score": self.geval_score},
                              ensure_ascii=False)

        if name == "Steps":
            # Arena 轮1：生成 evaluation_steps（显式传 steps 可省这一轮）。
            return json.dumps({"steps": ["check accuracy", "check completeness"]}, ensure_ascii=False)

        if name == "Winner":
            # Arena 轮2：必须从 prompt 里提取假名列表并返回其中之一（真名已被匿名化，prompt 里只有假名）。
            fake = self._pick_fake_name(pstr)
            return json.dumps({"winner": fake, "reason": f"winner route picked {fake}"}, ensure_ascii=False)

        if name == "RewrittenReason":
            # Arena 轮3：把假名 reason 改写回真名。短 ASCII 文本即可。
            return json.dumps({"rewritten_reason": "reason rewritten back to real contestant names"},
                              ensure_ascii=False)

        # 兜底：没特判的 schema 用通用递归 dummy（防炸，本篇基本走不到）
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return json.dumps(dummy_model(schema), ensure_ascii=False, default=str)
        return json.dumps({"reason": "fallback", "score": 8}, ensure_ascii=False)

    @staticmethod
    def _pick_fake_name(prompt_str: str) -> str:
        """从 prompt 文本里按 FAKE_NAMES 规范顺序找出出现的假名，返回第一个（确定性路由）。

        为什么不能硬编码一个假名？因为 format_arena_test_case 每次 random.shuffle 分配假名，
        硬编码的名字这一轮可能根本没被用上 -> dummy_to_real_names[winner] 直接 KeyError。
        """
        for cand in FAKE_NAMES:                       # FAKE_NAMES 规范顺序，保证确定性
            if re.search(rf"\b{re.escape(cand)}\b", prompt_str):
                return cand
        return FAKE_NAMES[0] if FAKE_NAMES else "Alice"

    def generate(self, prompt: str, schema=None, **kwargs) -> str:
        time.sleep(self.delay)
        return self._respond(prompt, schema)

    async def a_generate(self, prompt: str, schema=None, **kwargs) -> str:
        await asyncio.sleep(self.delay)
        return self._respond(prompt, schema)

    def last_prompt(self, schema_name: str):
        """取最近一次某 schema 的 prompt 文本（用来实证 Arena 匿名化）。"""
        for nm, p in reversed(self.prompts):
            if nm == schema_name:
                return p
        return None


# ===== 假 Jev FakeJev：JevEval 的 System One 评委，回校准概率而不是文字 =====
class FakeJev(DeepEvalBaseSystemOneModel):
    """0 成本假 Jev。契约（已核验 base_model.py / system_one/schema.py）：
      * 抽象方法 = load_model / decide / a_decide / get_model_name（4 个都要实现，否则 ABC 不让实例化）。
      * decide(state, questions) -> (SystemOneAnswers, cost)。questions 是 {"q_0": NoulQuestion|ScoreQuestion|ChoiceQuestion, ...}。
      * SystemOneAnswers 有三个桶：nouls{key:NoulAnswer(probability)} / scores{key:ScoreAnswer(score,probabilities,confidence)}
        / choices{key:ChoiceAnswer(choice,probabilities,confidence)}。
    我们返回固定校准概率，好让 score=Σwv/Σw 可以手算对账。
    """

    def __init__(
        self,
        noul_p: float = 0.9,                       # Noul: P(true)
        score_index: float = 2.5,                  # Score: 期望等级索引（value = index/(档数-1)）
        score_dist=None,                           # Score: 各等级概率（按索引），默认 {0:0,1:.1,2:.3,3:.6}
        choice_probs=None,                         # Choice: 各选项概率（按选项名）
    ):
        # 不调 super().__init__：基类 __init__ 会 parse_model_name + load_model，这里直接置好属性即可。
        self.name = "FakeJev(0成本)"
        self.model = None
        self.noul_p = noul_p
        self.score_index = score_index
        self.score_dist = score_dist or {0: 0.0, 1: 0.1, 2: 0.3, 3: 0.6}   # 期望索引=0*0+1*.1+2*.3+3*.6=2.5
        self.choice_probs = choice_probs or {}
        self.calls: list = []                      # 每次 decide 记一批问题类型

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return self.name

    def decide(self, state, questions):
        answers = SystemOneAnswers()
        for key, q in questions.items():
            if isinstance(q, NoulQuestion):
                self.calls.append("noul")
                GLOBAL_JEV_CALLS.append("noul")
                answers.nouls[key] = NoulAnswer(probability=self.noul_p)
            elif isinstance(q, ScoreQuestion):
                self.calls.append("score")
                GLOBAL_JEV_CALLS.append("score")
                top = len(q.levels) - 1
                probs = {i: float(p) for i, p in self.score_dist.items() if 0 <= i <= top}
                answers.scores[key] = ScoreAnswer(score=float(self.score_index), probabilities=probs, confidence=0.6)
            elif isinstance(q, ChoiceQuestion):
                self.calls.append("choice")
                GLOBAL_JEV_CALLS.append("choice")
                probs = {nm: float(self.choice_probs.get(nm, 0.0)) for nm in q.options}
                pick = max(probs, key=probs.get) if probs else ""
                answers.choices[key] = ChoiceAnswer(choice=pick, probabilities=probs, confidence=0.5)
        return answers, None                       # cost=None：非原生模型不计费

    async def a_decide(self, state, questions):
        return self.decide(state, questions)


# ===== 打印小工具 =====
def bucket(calls: list) -> str:
    """把调用序列按 schema 类名分桶成 'A x2 -> B x1' 的紧凑字符串。"""
    if not calls:
        return "(0 次)"
    c = Counter(calls)
    return "  ".join(f"{k}x{v}" for k, v in c.items())


def jev_report(label: str, metric: "JevEval") -> None:
    print(f"   {label}")
    print(f"      score={metric.score:.6f}  success={metric.success}  threshold={metric.threshold}"
          f"  strict_mode={metric.strict_mode}  confidence={metric.confidence}")


# ===== 测试数据 —— 延续系列的 SLAM 主题 =====
SLAM_INPUT = "请在面试中解释 SLAM 是什么，并说明你的回答思路。"      # 故意不含"框架"，避免污染路由
SLAM_EXPECTED = "SLAM 是同步定位与建图，是移动机器人自主导航的基础能力。"

# 用例 A：结构规范（actual_output 含"框架"）-> Binary 路由判 True，走进术语水平分支
CASE_A = LLMTestCase(
    name="cand_A_structured",
    input=SLAM_INPUT,
    actual_output="我用分层框架来组织回答：感知层、定位层、建图层、规划层，逐层说明 SLAM 在每层的作用。",
    expected_output=SLAM_EXPECTED,
)
# 用例 B：结构松散（不含"框架"）-> Binary 路由判 False，被门控挡在 0 分
CASE_B = LLMTestCase(
    name="cand_B_rambling",
    input=SLAM_INPUT,
    actual_output="SLAM 大概就是边定位边建图吧，嗯……具体细节我记不太清了，反正是机器人会用到的东西。",
    expected_output=SLAM_EXPECTED,
)

print(LINE + "\nlearn_06：deepeval 进阶指标篇 —— JevEval / DAGMetric / ArenaGEval（全程 0 成本，默认不联网）"
      + f"\n（假评委每次调用固定 sleep {DELAY}s，纯为让'调用次数'在计时上可见）\n" + LINE)


# ===== 实验 1：开场地图 —— 三指标定位 + 打分权让渡光谱 =====
print("\n" + LINE + "\n实验 1：开场地图 —— 三个进阶指标各解决什么问题，和 GEval 差在哪\n" + LINE)
POSITION = [
    ("JevEval", "把'判断'拆成 Noul/Score/Choice 三类问题，交给校准概率分类器 Jev 回答；",
     "score=Σwv/Σw 是确定性公式，reason 是确定性 verbalise，全程不联网、可复现。要概率校准就用它。"),
    ("DAGMetric", "把评审流程画成有向无环图：TaskNode 抽取 → 判断节点路由 → VerdictNode 叶子给分；",
     "叶子 score/10 归一化，或把打分权再转交给子指标（GEval）。规则能枚举、要可解释的门控就用它。"),
    ("ArenaGEval", "不打绝对分，而是让多个回答同台竞技选 winner；真名→假名匿名化 + 洗牌消除位置偏见；",
     "没有 score/threshold，只有 winner(str)。compare() 跑多条统计胜场。比'两家谁更好'就用它。"),
]
for nm, one, detail in POSITION:
    print(f"\n[{nm}]  {one}")
    print(f"        {detail}")

print("\n" + SUB)
print("打分权让渡光谱（谁来做最终决定）：")
print("  ExactMatch/PatternMatch --> DAGMetric --> JevEval --> GEval")
print("  规则写死(0评委)          你画树+叶子给分   概率校准+固定公式   评委自由裁量(最贵最模糊)")
print("  ArenaGEval 在这条线之外：它不评'好不好'，而评'谁更好'（pairwise），产物是 winner 不是 score。")
print("  一句话：越往右越依赖评委、越能处理模糊主观；越往左越确定、越省钱、越可复现。")


# ===== 实验 2：JevEval 实操 —— 假 Jev 本地零成本真跑 + 公式手算对账 =====
print("\n" + LINE + "\n实验 2：JevEval 实操 —— FakeJev 回校准概率，measure 后手算 Σwv/Σw 与 metric.score 对账\n" + LINE)
print("先核验 DeepEvalBaseSystemOneModel 契约（models/base_model.py）：")
print(f"   抽象方法 = {sorted(DeepEvalBaseSystemOneModel.__abstractmethods__)}")
print("   decide(state, questions) -> (SystemOneAnswers{nouls,choices,scores}, cost)；FakeJev 已实现全部 4 个抽象方法。")

# 三个问题：Noul(weight=2) / Score(4 档) / Choice(含 None credit 的"不适用"选项)
JEV_QUESTIONS = [
    Noul(statement="回答把 SLAM 说成了'定位与建图同时进行'。", weight=2.0),
    Score(question="回答的结构化程度如何？",
          levels=["毫无结构", "结构松散", "结构尚可", "结构清晰"], weight=1.0),
    Choice(question="回答对 SLAM 作用的判断属于哪一类？",
           options={"完全正确": 1.0, "部分正确": 0.5, "错误": 0.0, "不适用": None}, weight=1.0),
]
print("\n构造 3 个问题（打印字段，证明 questions 是 Noul/Score/Choice 而非 criteria/evaluation_steps）：")
for i, q in enumerate(JEV_QUESTIONS):
    extra = ""
    if isinstance(q, Score):
        extra = f" levels={q.levels}"
    elif isinstance(q, Choice):
        extra = f" options={q.options}（None=不适用，概率质量≥0.5 则整题跳过）"
    print(f"   q_{i} [{q.type}] weight={q.weight} :: {q.text}{extra}")

# FakeJev 的固定校准概率（与下面手算一一对应）
CHOICE_PROBS = {"完全正确": 0.6, "部分正确": 0.2, "错误": 0.1, "不适用": 0.1}
jev = FakeJev(noul_p=0.9, score_index=2.5, score_dist={0: 0.0, 1: 0.1, 2: 0.3, 3: 0.6}, choice_probs=CHOICE_PROBS)

jev_metric = JevEval(
    name="slam_jev",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],   # 给了 params 就评用例字段；不给(None)才评 trace
    questions=JEV_QUESTIONS,
    system_one_model=jev,                                  # 注意：叫 system_one_model，不叫 model
    threshold=0.5,
    async_mode=False,                                      # 同步走 decide()，确定性、好看日志
)
t0 = time.perf_counter()
jev_metric.measure(CASE_A, _show_indicator=False)
dt = time.perf_counter() - t0
print(f"\nmeasure(CASE_A) 完成，耗时 {dt*1000:.0f}ms；FakeJev.decide 全程只被调 1 次就一次性答完 3 题（源码 measure->_decide 一次传入 build_questions(全部问题)，这就是 Jev 比 DAG/Arena 省调用的关键）；按题型计数 {len(jev.calls)} 条：{bucket(jev.calls)}")
jev_report("[JevEval / 非 strict]", jev_metric)

# ---- 手算 Σwv/Σw 与 metric.score 对账（证明真的读懂了公式）----
noul_v = 0.9                                   # Noul: value = P(true)
score_v = 2.5 / (4 - 1)                        # Score: value = 期望索引/(档数-1) = 2.5/3
applicable = {k: v for k, v in CHOICE_PROBS.items() if k != "不适用"}
na_mass = CHOICE_PROBS["不适用"]               # 不适用概率质量 0.1 < 0.5 -> 本题适用
mass = sum(applicable.values())                # 0.6+0.2+0.1 = 0.9
choice_v = sum(CHOICE_PROBS[k] * credit for k, credit in
               {"完全正确": 1.0, "部分正确": 0.5, "错误": 0.0}.items()) / mass   # (0.6+0.1+0)/0.9
manual = (2.0 * noul_v + 1.0 * score_v + 1.0 * choice_v) / (2.0 + 1.0 + 1.0)
print("\n   手算 Σ(w·v)/Σw 对账：")
print(f"      Noul   w=2  v=P(true)={noul_v:.4f}                       -> w·v={2.0*noul_v:.4f}")
print(f"      Score  w=1  v=期望索引2.5/(4-1)={score_v:.4f}             -> w·v={score_v:.4f}")
print(f"      Choice w=1  v=(0.6·1+0.2·0.5+0.1·0)/(0.6+0.2+0.1)={choice_v:.4f} -> w·v={choice_v:.4f}")
print(f"      不适用概率质量={na_mass}（<0.5，整题保留参与加权）")
print(f"      手算 score = {manual:.6f}   vs   metric.score = {jev_metric.score:.6f}"
      f"   差={abs(manual - jev_metric.score):.2e}  {'[OK] 对得上' if abs(manual - jev_metric.score) < 1e-9 else '[NO] 不一致'}")

print("\n   score_breakdown（每题的 value / applicable / probabilities）：")
for o in jev_metric.score_breakdown:
    probs = {k: round(v, 3) for k, v in o["probabilities"].items()}
    print(f"      [{o['type']:<6}] w={o['weight']:g} value={o['value']:.4f} applicable={o['applicable']} probs={probs}")

# ---- strict_mode：0/1 退化 ----
jev_strict = JevEval(
    name="slam_jev_strict",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
    questions=JEV_QUESTIONS,
    system_one_model=jev,
    strict_mode=True,          # threshold 被强制成 1；score 退化成"全过=1 否则=0"
    async_mode=False,
)
jev_strict.measure(CASE_A, _show_indicator=False)
jev_report("\n[JevEval / strict_mode=True]", jev_strict)
print("      strict 判定（passes_strictly）：Noul P(true)≥0.5 / Score argmax==最高档 / Choice argmax 的 credit≥1.0")
for o in jev_strict.score_breakdown:
    print(f"      [{o['type']:<6}] strict_pass={o['passed']}")
print(f"      -> 三题全过，strict score 从连续的 {jev_metric.score:.4f} 退化成 {jev_strict.score:.1f}（全有或全无）")

print("\n   reason（确定性 verbalise，不调任何模型；分档词 0.85/0.65/0.35/0.15）：")
print("      " + str(jev_metric.reason).replace("\n", "\n      ")[:600])


# ===== 实验 3：JevEval 坑位三连（try/except 打印真实异常类型） =====
print("\n" + LINE + "\n实验 3：JevEval 坑位三连 —— 传 model= / Score 档位不足 / 缺 trace\n" + LINE)

print("① JevEval 没有 model 参数（它叫 system_one_model）；按 GEval 习惯传 model= 会怎样：")
try:
    JevEval(name="bad", questions=[Noul(statement="x")], model=FakeJev())   # 故意传错参数名
except TypeError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")

print("\n② Score 的 levels 少于 2 档（MIN_SCORE_LEVELS=2）会怎样：")
try:
    Score(question="结构化程度？", levels=["只有一档"])                       # 触发 field_validator
except Exception as e:
    print(f"   -> {type(e).__name__}: {str(e)[:110]}")

print("\n③ evaluation_params=None 时 JevEval 评的是 trace；用例没有 _trace_dict 会怎样：")
jev_trace = JevEval(name="trace_only", questions=[Noul(statement="轨迹里有回环检测。")],
                    system_one_model=FakeJev(), async_mode=False)            # 不传 evaluation_params
print(f"   requires_trace={jev_trace.requires_trace}（= not evaluation_params）")
try:
    jev_trace.measure(CASE_A, _show_indicator=False)                         # CASE_A 是普通用例，无 trace
except MissingTestCaseParamsError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")
    print(f"      metric.error 也被写入：{str(jev_trace.error)[:60]!r}")
print("   结论：想评普通 LLMTestCase 必须显式给 evaluation_params；要评整条 agent 轨迹才用 @observe 产生 trace。")


# ===== 实验 4：DAGMetric 主演示 —— 面试门控 DAG，两条用例走两条分支 =====
print("\n" + LINE + "\n实验 4：DAGMetric 主演示 —— 面试门控 DAG（TaskNode 抽取 → Binary 框架门控 → NonBinary 术语水平）\n" + LINE)
print("拓扑（用 add_node/add_verdict 自顶向下连边，不用已弃用的 children=）：")
print("   TaskNode(抽取要点)")
print("     `- BinaryJudgementNode(criteria 含 'framework')")
print("          |- verdict=False -> VerdictNode(score=0)            [门控不过，直接 0 分]")
print("          `- verdict=True  -> NonBinaryJudgementNode(术语水平)")
print("                               |- 'expert'   -> VerdictNode(score=10)")
print("                               |- 'adequate' -> VerdictNode(score=6)")
print("                               `- 'weak'     -> VerdictNode(score=3)")
print("路由表：FakeJudge 看 prompt 里有没有'框架'——CASE_A 有(判 True 进术语分支)，CASE_B 没有(判 False 被门控)。")


def build_gate_dag() -> DeepAcyclicGraph:
    task = TaskNode(instructions="Extract the key points of the candidate's answer.",
                    output_label="key_points", label="extract",
                    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT])
    binary = BinaryJudgementNode(criteria="Whether the answer follows a clear structural framework.",
                                 label="framework_gate",
                                 evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
    nonbinary = NonBinaryJudgementNode(criteria="Terminology level of the answer.",
                                       label="term_level",
                                       evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
    task.add_node(binary)                                  # TaskNode -> Binary
    binary.add_verdict(verdict=False, score=0)             # False 叶子：0 分
    binary.add_verdict(verdict=True, then=nonbinary)       # True 叶子：转交术语水平节点
    nonbinary.add_verdict(verdict="expert", score=10)
    nonbinary.add_verdict(verdict="adequate", score=6)
    nonbinary.add_verdict(verdict="weak", score=3)
    return DeepAcyclicGraph(root_nodes=[task])


JUDGE4 = FakeJudge(nonbinary_pref="adequate")              # 术语水平路由到 'adequate' -> score 6
for case in (CASE_A, CASE_B):
    dag_metric = DAGMetric(name="interview_gate", dag=build_gate_dag(), model=JUDGE4,
                           threshold=0.5, include_reason=True, async_mode=False)
    n0 = len(JUDGE4.calls)
    t0 = time.perf_counter()
    dag_metric.measure(case, _show_indicator=False)
    dt = time.perf_counter() - t0
    used = JUDGE4.calls[n0:]
    print(f"\n   用例 {case.name}（actual_output 含'框架'={('框架' in case.actual_output)}）  耗时 {dt*1000:.0f}ms")
    print(f"      score={dag_metric.score}  success={dag_metric.success}  threshold={dag_metric.threshold}")
    print(f"      reason={str(dag_metric.reason)[:60]!r}")
    print(f"      评委调用 {len(used)} 次：{bucket(used)}")
    print(f"      调用链：{' -> '.join(used)}")
    if case is CASE_A:
        print(f"      验证 ÷10 归一化：叶子 VerdictNode(score=6) -> metric.score = 6/10 = {dag_metric.score}")
        print(f"      走的是 True 分支：TaskNode -> Binary(True) -> NonBinary('adequate') -> 叶子(6)，共 4 次调用")
    else:
        print(f"      验证 ÷10 归一化：叶子 VerdictNode(score=0) -> metric.score = 0/10 = {dag_metric.score}")
        print(f"      走的是 False 门控：TaskNode -> Binary(False) -> 叶子(0)，术语节点根本没被访问，共 3 次调用")

# 证明 MetricScoreReason 的 prompt 里确实带着 DAG 遍历路径（真评委会据此写评语）
mr_prompt = JUDGE4.last_prompt("MetricScoreReason")
if mr_prompt:
    hit = [kw for kw in ("framework_gate", "term_level", "Verdict", "extract") if kw in mr_prompt]
    print(f"\n   MetricScoreReason 的 prompt 是否引用遍历路径：命中节点标签/verdict 关键词 = {hit}")
    print(f"   （prompt 前 160 字）：{mr_prompt[:160]!r}")
print("\n结论：同一棵树，路由不同 -> 分支不同 -> 调用次数(4 vs 3)和 score(0.6 vs 0.0)都不同。这就是 DAG 的'可解释门控'。")


# ===== 实验 5：DAGMetric 组合技 —— VerdictNode 的 child 挂一个 GEval（打分权转交） =====
print("\n" + LINE + "\n实验 5：DAGMetric 组合技 —— 走到某个叶子时，把打分权转交给子指标 GEval\n" + LINE)
print("做法：VerdictNode(verdict=True, then=GEval(...))。runner 发现 child 不是节点而是指标，")
print("      就调 _run_child_metric：用 DAG 的 model 重建 GEval（传 evaluation_steps 省掉轮1 生成 steps），")
print("      measure 后把 child.score / child.reason 直接搬给 DAG metric（不再调 MetricScoreReason）。")

# 先把假评委造出来：GEval 构造函数不传 model 会默认落 OpenAI（无 key 直接 DeepEvalError，见实验 8④）。
JUDGE5 = FakeJudge(geval_score=8.0)                       # 子 GEval 回 ReasonScore(score=8)
child_geval = GEval(
    name="depth_score",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
    evaluation_steps=["Check technical depth of the SLAM explanation.", "Check correctness of terms."],
    # 故意不给 criteria：_build_child_metric 见 criteria 为空才会用 evaluation_steps，从而省掉轮1 生成 steps。
    # model 传谁其实无所谓——运行时 DAG 的 _build_child_metric 会用「DAG metric 自己的 model」重建一个新 GEval
    # （见 nodes.py:108-120：args['model']=metric.model），子 GEval 构造时带的 model 会被整个丢弃。
    # 这里传 JUDGE5 只是为了让构造阶段不落到 OpenAI 默认值（否则 require_secret_api_key 抛 DeepEvalError）。
    model=JUDGE5,
)
task5 = TaskNode(instructions="Extract the key points.", output_label="key_points",
                 evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
binary5 = BinaryJudgementNode(criteria="Whether the answer follows a clear structural framework.",
                              evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
task5.add_node(binary5)
binary5.add_verdict(verdict=False, score=0)               # 门控不过 -> 固定 0 分
binary5.add_verdict(verdict=True, then=child_geval)       # 门控通过 -> 打分权交给 GEval
dag5 = DeepAcyclicGraph(root_nodes=[task5])

dag5_metric = DAGMetric(name="gate_then_geval", dag=dag5, model=JUDGE5,
                        threshold=0.5, include_reason=True, async_mode=False)
n0 = len(JUDGE5.calls)
dag5_metric.measure(CASE_A, _show_indicator=False)        # CASE_A 含'框架' -> True 分支 -> GEval
used5 = JUDGE5.calls[n0:]
print(f"\n   用例 CASE_A 走 True 分支 -> 子 GEval 接管打分")
print(f"      DAG metric.score={dag5_metric.score}  success={dag5_metric.success}")
print(f"      score 来源：子 GEval 的 ReasonScore(score=8) -> GEval 归一化 8/10=0.8 -> 搬给 DAG metric.score")
print(f"      reason={str(dag5_metric.reason)[:60]!r}（来自子 GEval，不是 MetricScoreReason）")
print(f"      评委调用 {len(used5)} 次：{bucket(used5)}  链路：{' -> '.join(used5)}")
print("      注意：没有 MetricScoreReason 调用——叶子是指标时，评语直接复用子指标的 reason。")


# ===== 实验 6：DAG 坑位五连（每个 try/except 或 catch_warnings 打印真实行为） =====
print("\n" + LINE + "\n实验 6：DAG 坑位五连 —— 连边/校验/检环的真实报错\n" + LINE)

print("① 用已弃用的 children= 自底向上构造（应弹 DeprecationWarning，提醒改用 add_verdict）：")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _bn = BinaryJudgementNode(
        criteria="demo",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        children=[VerdictNode(verdict=True, score=1), VerdictNode(verdict=False, score=0)],   # 弃用写法
    )
dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
print(f"   -> 抓到 {len(dep)} 条 DeprecationWarning")
for w in dep:
    print(f"      [{w.category.__name__}] {re.sub(r'\s+', ' ', str(w.message))[:150]}")

print("\n② VerdictNode 同时给 score 和 child（二者互斥）：")
try:
    VerdictNode(verdict=True, score=5, child=TaskNode(instructions="x", output_label="y",
                                                      evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT]))
except ValueError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")

print("\n③ BinaryJudgementNode 只加一个 verdict（必须 True/False 各一）：")
_b3 = BinaryJudgementNode(criteria="only one verdict", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
_b3.add_verdict(verdict=True, score=1)                     # 只加了 True，缺 False
try:
    DeepAcyclicGraph(root_nodes=[_b3])                     # 建图时 _validate 触发
except ValueError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")

print("\n④ 两个 root 且其中含 judgement 节点（ judgement 作 root 时只能有一个 root）：")
_r1 = BinaryJudgementNode(criteria="r1", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
_r2 = BinaryJudgementNode(criteria="r2", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
try:
    DeepAcyclicGraph(root_nodes=[_r1, _r2])
except ValueError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:110]}")

print("\n⑤ 造环 a.add_node(b); b.add_node(a)（DFS 检环）：")
_a = TaskNode(instructions="a", output_label="oa", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
_b = TaskNode(instructions="b", output_label="ob", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT])
_a.add_node(_b)
_b.add_node(_a)                                            # b 又指回 a -> 环
try:
    DeepAcyclicGraph(root_nodes=[_a])
except ValueError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")
print("   补充：DAGMetric.__init__ 里还会再 is_valid_dag_from_roots 复检一次，环同样抛 'Cycle detected in DAG graph.'")


# ===== 实验 7：ArenaGEval 主演示 —— 3 个 contestant 同台，匿名化 + compare 胜场 =====
print("\n" + LINE + "\n实验 7：ArenaGEval 主演示 —— 3 个模型回答同台竞技，假名匿名化，compare() 统计胜场\n" + LINE)
ARENA_INPUT = "请解释 SLAM 在移动机器人中的作用。"
ARENA_EXPECTED = SLAM_EXPECTED
CONTESTANTS = [
    ("Qwen-base", "SLAM 让机器人边定位边建图，是自主导航的基础。"),
    ("Qwen-lora", "SLAM 是同步定位与建图：激光或视觉路线，配合回环检测，支撑未知环境自主导航。"),
    ("Qwen-lora-v2", "SLAM（同步定位与建图）让机器人在未知环境里同时估计位姿并增量建图，"
                     "激光/视觉两条路线，用 ATE/RPE 评估精度，是自主导航的核心能力。"),
]


def make_arena_case(q: str, outputs: list) -> ArenaTestCase:
    """同 input、同 expected_output、不同 actual_output —— 这是 ArenaTestCase 的硬性校验。"""
    return ArenaTestCase(contestants=[
        Contestant(name=nm, test_case=LLMTestCase(input=q, actual_output=out, expected_output=ARENA_EXPECTED))
        for nm, out in outputs
    ])


arena_case = make_arena_case(ARENA_INPUT, [(nm, out) for nm, out in CONTESTANTS])
JUDGE7 = FakeJudge()
arena_metric = ArenaGEval(
    name="slam_arena",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
    criteria="Which answer explains SLAM most accurately and completely?",   # 只给 criteria -> 轮1 会生成 steps
    model=JUDGE7,
    async_mode=False,
)
n0 = len(JUDGE7.calls)
t0 = time.perf_counter()
winner = arena_metric.measure(arena_case, _show_indicator=False)
dt = time.perf_counter() - t0
used7 = JUDGE7.calls[n0:]
print(f"单条 measure(arena_case) 完成，耗时 {dt*1000:.0f}ms")
print(f"   winner={winner!r}（measure 的返回值就是 winner 名，不是分数）")
print(f"   reason={str(arena_metric.reason)[:70]!r}  <- 轮3 已把假名改写回真名")
print(f"   评委调用 {len(used7)} 次：{bucket(used7)}  链路：{' -> '.join(used7)}")
print(f"   三轮：Steps(轮1 生成步骤) -> Winner(轮2 用假名选) -> RewrittenReason(轮3 改写回真名)")
print(f"   BaseArenaMetric 没有 score/threshold/success 字段，只有 winner：hasattr(score)={hasattr(arena_metric, 'score')}")

# 实证匿名化：打印轮2 Winner 的 prompt 前 300 字，应只出现假名、不出现真名 'Qwen'
win_prompt = JUDGE7.last_prompt("Winner")
if win_prompt:
    head = win_prompt[:300]
    real_leak = [nm for nm, _ in CONTESTANTS if nm in win_prompt]
    fake_hit = [fn for fn in FAKE_NAMES if re.search(rf"\b{re.escape(fn)}\b", win_prompt)]
    print(f"\n   匿名化实证 —— 轮2 Winner 的 prompt 前 300 字：")
    print("      " + head.replace("\n", "\n      "))
    print(f"      prompt 里出现的假名 = {fake_hit}")
    print(f"      prompt 里泄漏的真名 = {real_leak or '（无，真名已被替换成假名）'}")
    print("      机制：真名->假名(Alice/Bob/...) + random.shuffle 顺序，消除'名字/位置'偏见；轮3 再映射回真名。")

# compare()：跑 3 条 arena case，统计胜场 dict（离线：is_confident 已被强制 False）
print("\n   compare() 跑 3 条 ArenaTestCase -> 胜场计数 dict（run_async=False 走同步分支，show_indicator=False 不打印进度条）：")
arena_cases = [
    make_arena_case(ARENA_INPUT, [(nm, out) for nm, out in CONTESTANTS]),
    make_arena_case("激光 SLAM 与视觉 SLAM 各有什么优劣？", [
        ("Qwen-base", "激光准，视觉便宜。"),
        ("Qwen-lora", "激光 SLAM 精度高但成本高，视觉 SLAM 便宜但受光照影响。"),
        ("Qwen-lora-v2", "激光 SLAM（GMapping/Cartographer）精度高、抗光照但贵；视觉 SLAM（ORB-SLAM/VINS）"
                         "成本低、可带尺度但受光照与纹理影响，需 IMU 融合。"),
    ]),
    make_arena_case("如何评估 SLAM 精度？", [
        ("Qwen-base", "看轨迹对不对。"),
        ("Qwen-lora", "用 ATE 和 RPE 对比真值轨迹。"),
        ("Qwen-lora-v2", "用 ATE/RPE 配合动捕或 RTK 真值轨迹评估，并统计回环检测成功率与漂移。"),
    ]),
]
compare_metric = ArenaGEval(
    name="slam_arena",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
    criteria="Which answer is better?",
    evaluation_steps=["Compare accuracy.", "Compare completeness."],   # 显式传 steps -> 省掉轮1
    model=JUDGE7,
    async_mode=False,
)
n0 = len(JUDGE7.calls)
buf = io.StringIO()
t0 = time.perf_counter()
with redirect_stdout(buf):                          # 吞掉 compare 收尾的富文本 '🎉 Arena completed!' 与登录提示
    win_counts = compare(
        arena_cases,
        compare_metric,
        name="learn06_compare",
        async_config=AsyncConfig(run_async=False),  # 同步分支才会在 show_indicator=False 时正常返回 winners
        display_config=DisplayConfig(show_indicator=False, print_results=False, inspect_after_run=False),
        error_config=ErrorConfig(ignore_errors=True),
    )
dt = time.perf_counter() - t0
usedc = JUDGE7.calls[n0:]
print(f"      胜场 dict = {win_counts}（总胜场={sum(win_counts.values())}，应等于 arena case 数 {len(arena_cases)}）")
print(f"      compare 阶段评委调用 {len(usedc)} 次：{bucket(usedc)}  耗时 {dt:.2f}s")
print(f"      每条 2 次（Winner+RewrittenReason，省了 Steps）：3 条 = {3*2} 次，对得上={len(usedc)==3*2}")
print("      真赢家由'假名->真名'映射决定：FakeJudge 固定选 prompt 里规范序最靠前的假名，演示的是机制而非真实优劣。")


# ===== 实验 8：Arena 坑位四连 =====
print("\n" + LINE + "\n实验 8：Arena 坑位四连 —— input 不一致 / 塞进 evaluate() / 读 score / model=None\n" + LINE)

print("① contestant 之间 input 不同（ArenaTestCase.__post_init__ 校验）：")
try:
    ArenaTestCase(contestants=[
        Contestant(name="m1", test_case=LLMTestCase(input="问题甲", actual_output="a")),
        Contestant(name="m2", test_case=LLMTestCase(input="问题乙", actual_output="b")),   # input 不同
    ])
except ValueError as e:
    print(f"   -> {type(e).__name__}: {str(e)[:80]}")

print("\n② 把 ArenaGEval 塞进 evaluate()（evaluate 只收 BaseMetric/BaseConversationalMetric）：")
_plain_case = LLMTestCase(name="plain", input=SLAM_INPUT, actual_output="SLAM 是定位与建图。")
_arena_for_eval = ArenaGEval(name="misuse", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
                             criteria="x", model=FakeJudge(), async_mode=False)
try:
    evaluate(
        test_cases=[_plain_case],
        metrics=[_arena_for_eval],
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(show_indicator=False, print_results=False, inspect_after_run=False),
        cache_config=CacheConfig(write_cache=False),
        error_config=ErrorConfig(ignore_errors=True),
    )
except Exception as e:
    print(f"   -> {type(e).__name__}: {str(e)[:100]}")
    print("      根因：evaluate() 第一步就调 validate_evaluate_inputs（evaluate.py:235），对每个 metric 做 isinstance(metric, BaseMetric) 校验；")
    print("            ArenaGEval 继承的是 BaseArenaMetric（不是 BaseMetric）-> 立刻抛 ValueError，根本走不到后面的 threshold 检查。Arena 只能走 compare()。")

print("\n③ 读 arena metric 的 score / 给构造函数传 threshold：")
try:
    _ = arena_metric.score                               # measure 之后也没有 score 字段
except AttributeError as e:
    print(f"   metric.score -> {type(e).__name__}: {str(e)[:70]}")
try:
    ArenaGEval(name="bad", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT], criteria="x",
               threshold=0.5, model=FakeJudge())          # ArenaGEval.__init__ 不收 threshold
except TypeError as e:
    print(f"   ArenaGEval(threshold=0.5) -> {type(e).__name__}: {str(e)[:80]}")

print("\n④ 不传 model 时构造即落 OpenAI（源码：initialize_model(None)->OpenAIModel；此处只验证行为，不联网）：")
try:
    _openai_arena = ArenaGEval(name="default_model", evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
                               criteria="x")              # model=None
    print(f"   -> 构造成功，evaluation_model={_openai_arena.evaluation_model!r}（构造阶段不发请求）")
    print("      若环境无 OPENAI_API_KEY，这一步会直接抛 DeepEvalError；无论哪种都不会联网。")
except Exception as e:
    print(f"   -> {type(e).__name__}: {str(e)[:90]}")
    print("      结论：model=None='默认 OpenAI'，构造时就要求 OPENAI_API_KEY；想用别的评委必须传自定义子类。")


# ===== 实验 9：收尾对照表 + 选型口诀 + 项目对接 =====
print("\n" + LINE + "\n实验 9：四指标对照表 + 选型口诀 + 项目对接\n" + LINE)
ROWS = [
    # 指标, 决策者, 评委调用轮次/用例, score 语义, 入口, 适用
    ("GEval", "评委 LLM 自由裁量", "2（steps 可省）+1 reason", "0~1 连续，score>=threshold",
     "evaluate() / measure()", "主观模糊、要文字标准"),
    ("JevEval", "校准概率分类器 Jev", "1 次 decide（不联网）", "Σwv/Σw 确定性公式，可 strict 退化 0/1",
     "measure()（要 system_one_model）", "要概率校准、可复现"),
    ("DAGMetric", "你画的决策树", "每节点 1 次 + 叶子 reason 1 次", "叶子 score/10，或转交子指标",
     "measure()（要 DeepAcyclicGraph）", "规则能枚举、要门控可解释"),
    ("ArenaGEval", "评委 LLM 选 winner", "3（Steps/Winner/RewrittenReason）", "无 score，只有 winner(str)",
     "compare()（不进 evaluate）", "比两家/多家谁更好"),
]
# 中文是全角（占 2 列），f"{x:<11}" 只按字符数补空格会错位；改用 "= / |" 分隔的紧凑两行式，天然对齐。
print("   四指标对照（决策者 / 调用轮次 / score 语义 / 入口 / 适用）：")
for name, decider, rounds, semantics, entry, use in ROWS:
    print(f"   [{name}]  决策者={decider} | 调用轮次={rounds}")
    print(f"       score 语义={semantics} | 入口={entry} | 适用={use}")

print("\n   选型口诀：")
print("      规则能枚举 -> DAG（画树，叶子给分，最可解释）")
print("      要概率校准 -> Jev（Noul/Score/Choice，确定性公式，可复现不联网）")
print("      主观模糊   -> GEval（给文字标准，评委裁量，最灵活也最贵）")
print("      比两家好坏 -> Arena（匿名化选 winner，compare 统计胜场）")

print("\n   项目对接（只读，不改任何既有文件）：")
PAIRWISE = PROJECT_ROOT / "eval_scripts_method" / "run_pairwise.py"
S0_BATCH = PROJECT_ROOT / "eval_scripts_method" / "run_s0_batch.py"
print(f"      eval_scripts_method/run_pairwise.py 存在={PAIRWISE.exists()}：它是 ArenaGEval 的'手写前身'——")
print("         自己 for 循环两两比对、自己维护计数器；ArenaGEval + compare() 把这套'匿名化+胜场统计'标准化了。")
print(f"      eval_scripts_method/run_s0_batch.py 存在={S0_BATCH.exists()}：s0 面试门控（低级错误一票否决）本质是规则树，")
print("         可以 DAG 化——TaskNode 抽取错误点 -> BinaryJudgementNode(有无低级错误) -> False 叶子 score=0 / True 转交 GEval 打四维分。")
print("      metrics/s0_standard_metric.py 的'标准分'适合做 DAG 叶子上挂的子 GEval（实验 5 的组合技）。")


# ===== 总览：零联网佐证 + 调用分桶 + 通关自测 =====
print("\n" + LINE + "\n总览：评委调用分桶计数（佐证默认零联网）\n" + LINE)
print(f"   LLM 评委路径（FakeJudge.generate/a_generate）总调用 = {len(GLOBAL_JUDGE_CALLS)} 次")
print(f"      按 schema 分桶：{bucket(GLOBAL_JUDGE_CALLS)}")
print(f"   System One 路径（FakeJev.decide 内问题）总计数 = {len(GLOBAL_JEV_CALLS)} 次")
print(f"      按问题类型分桶：{bucket(GLOBAL_JEV_CALLS)}")
print(f"   真实 HTTP 请求 = 0 次（FakeJudge/FakeJev 全程本地返回；compare 收尾 is_confident 已强制 False）")

print("\n" + LINE + "\n通关自测（合上脚本，试着回答）\n" + LINE)
for q in [
    "Q1: JevEval 的评委参数叫什么（为何不是 model）？Σwv/Σw 里 Noul/Score/Choice 的 v 各怎么从概率映射到 [0,1]？Choice 的 None credit 是什么意思？",
    "Q2: strict_mode 下 score 怎么退化？evaluation_params=None 时评什么、普通用例为何报 MissingTestCaseParamsError？",
    "Q3: DAG 里 VerdictNode(score=6) 对应 metric.score 多少、为何？include_reason 多调哪个 schema？child 挂 GEval 时 score/reason 从哪来、为何没有 MetricScoreReason？",
    "Q4: 连边为何推荐 add_node/add_verdict 而非 children=？BinaryJudgementNode 作 root 时对 root 数量有何限制？造环抛什么？",
    "Q5: ArenaGEval 三轮各调什么 schema、哪轮可省？Winner 为何必须回假名？它为何不能塞进 evaluate()、有无 score/threshold、该用哪个入口？",
]:
    print("   " + q)

print("\n" + LINE + "\nlearn_06 跑完：JevEval(概率校准) / DAGMetric(决策树) / ArenaGEval(竞技选 winner) 三种'打分权让渡'都已实证。\n" + LINE)
