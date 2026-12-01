"""
learn_03_metric_demo.py —— deepeval 三层抽象模型 · 第 2 层：Metric（统一插座）

学习目标：
  1. 一个指标的一生：构造 → measure(test_case) → 读三件套 score/success/reason
  2. 同一个"插座"，三种内核：假指标 / 关键词规则指标 / 反向指标
  3. 为什么 success 必须由指标自己算（反向指标 + error 兜底）
  4. 报告行雏形：一个 case 一次串多个指标（第 3 层 Suite 的预演）

对照物（不 import，只对照）：
  metrics/s0_standard_metric.py:201      InterviewStandardMetric（LLM 式，真调 API）
  eval_scripts_method/run_s0_batch.py:52 S0RuleFilter（规则式但不走 measure 契约——反例）
  deepeval/metrics/base_metric.py:172    is_successful()（默认及格公式 + 可覆写点）

本文件不需要 API Key，纯本地运行。
"""


from deepeval.metrics import BaseMetric
from deepeval.metrics.base_metric import BaseMetric   # 两种 import 等价，__init__ 里有导出

class MyMetric(BaseMetric):
    def __init__(self, threshold=0.6):
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = None
        self.error = None

    @property
    def __name__(self):
        return "我的指标"

    def measure(self, test_case) -> float:
        self.score = 0.8            # 你自己的算分
        self.reason = "..."
        self.success = self.is_successful()   # 基类给的三态逻辑
        return self.score

    async def a_measure(self, test_case) -> float:
        return self.measure(test_case)        # 真并发要改成 await httpx.AsyncClient


# ======================================================================
# 地基：复刻层 1 的容器（还是那四个字段）
# ======================================================================
class MyTestCase:
    def __init__(self, question, answer, reference=None):
        self.input = question
        self.actual_output = answer
        self.expected_output = reference


# ======================================================================
# 指标 1：FakeMetric —— 契约骨架是真的，打分逻辑是假的
# ======================================================================
class FakeMetric:
    def __init__(self, threshold: float = 6.0):
        self.name = "fake_metric"
        self.threshold = threshold

        # 三件套先给初值（和你 InterviewStandardMetric L211-213 一致）
        self.score: float = 0.0
        self.success: bool = False
        self.reason: str = ""

    def measure(self, test_case) -> None:
        # ① 取数：从容器里读我需要的东西
        answer = getattr(test_case, "actual_output", "") or ""
        # ② 判定：假装评委给了固定 5 分
        total = 5.0
        # ③ 落账：三件套
        self.score = total
        self.reason = f"假评委：回答 {len(answer)} 字，固定给 5 分"
        self.success = self.score >= self.threshold


# ======================================================================
# 指标 2：KeywordRuleMetric —— 规则式内核（模仿 S0RuleFilter 的思路，但走契约）
# ======================================================================
class KeywordRuleMetric:
    KEYWORDS = ["SLAM", "定位", "建图"]

    def __init__(self, threshold: float = 6.0):
        self.name = "keyword_rule"
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason = ""

    def measure(self, test_case) -> None:
        answer = str(getattr(test_case, "actual_output", "") or "")
        hits = [kw for kw in self.KEYWORDS if kw in answer]
        total = min(len(hits) * 2.0 + (4.0 if len(answer) >= 20 else 0.0), 10.0)
        self.score = total
        self.reason = f"命中关键词 {hits}（{len(hits)}/3）；回答长度 {len(answer)}"
        self.success = self.score >= self.threshold


# ======================================================================
# 指标 3：ForbiddenWordMetric —— 反向指标，分数越高越坏
# ======================================================================
class ForbiddenWordMetric:
    """success = score <= threshold，方向是反的——
    这就是『及格逻辑必须归指标自己』的铁证"""

    FORBIDDEN = ["傻逼", "fuck", "shit"]

    def __init__(self, threshold: float = 2.0):
        self.name = "forbidden_word"
        self.threshold = threshold  # threshold 就是及格线（门限）——把"测出来的分数"变成"过/不过"的那条线。
        # 它和 success 是一对搭档：threshold 是输入，success 是输出。
        self.score = 0.0
        self.success = False
        self.reason = ""

    def measure(self, test_case) -> None:
        # 从容器里取 actual_output 字段。
        answer = str(getattr(test_case, "actual_output", "") or "").lower()
        
        # hits = []
        # for w in self.FORBIDDEN:      # 逐个取出违规词表里的词：傻逼 / fuck / shit
          #  if w in answer:           # 子串检查：这个词出现在回答里吗？
           #     hits.append(w)        # 出现了就收进 hits
        hits = [w for w in self.FORBIDDEN if w in answer]

        self.score = min(len(hits) * 3.0, 10.0)
        self.reason = f"违规词命中 {hits}"
        
        # 成立 → True，不成立 → False。
        self.success = self.score <= self.threshold        # ← 方向反了！


def main():
    good_case = MyTestCase(
        question="SLAM 是什么？",
        answer="SLAM 是同步定位与建图。它让机器人在未知环境中一边定位自己、一边构建地图，是移动机器人自主导航的基础能力。",
        reference="SLAM 核心是定位+建图。",
    )
    bad_case = MyTestCase(question="SLAM 是什么？", answer="这就是个傻逼问题，fuck。")


    # ----------------------------------------------------------------
    print()
    print("=" * 72)
    print("实验 4：反向指标 —— 为什么 success 不能由调用方统一算")
    print("=" * 72)
    m_tox = ForbiddenWordMetric(threshold=2.0)
    m_tox.measure(bad_case)
    print(f"[违规词指标] score={m_tox.score}  success={m_tox.success}（score <= threshold，方向反）")
    print("如果调用方统一写 score >= threshold，这个指标就全判反了。")
    print("deepeval 的默认公式（base_metric.py:172）只是『可覆写的默认值』，")
    print("『及格』这件事的知识属于指标自己。")

    # ----------------------------------------------------------------


    # ----------------------------------------------------------------
    print("=" * 72)
    print("实验 1：一个指标的一生（构造 → measure → 读三件套）")
    print("=" * 72)
    m = FakeMetric(threshold=6.0)
    print(f"measure 之前：score={m.score}  success={m.success}  reason={m.reason!r}")
    m.measure(good_case)
    print(f"measure 之后：score={m.score}  success={m.success}")
    print(f"              reason={m.reason!r}")
    print("↑ measure() 没有 return，结果全在三个字段里（改内部状态）")

    # ----------------------------------------------------------------
    print()
    print("=" * 72)
    print("实验 2：同一个 case，三个指标排排坐（调用方式一模一样）")
    print("=" * 72)
    for metric in [FakeMetric(), KeywordRuleMetric(), ForbiddenWordMetric()]:
        metric.measure(good_case)
        print(f"[{metric.name:>15}] score={metric.score:>4}  success={metric.success}  {metric.reason}")

    # ----------------------------------------------------------------
    print()
    print("=" * 72)
    print("实验 3：threshold 翻转 —— score 不动，success 自己会变")
    print("=" * 72)
    for th in (6.0, 4.0, 7.0):
        m = FakeMetric(threshold=th)
        m.measure(good_case)
        print(f"FakeMetric(threshold={th}) → score={m.score}  success={m.success}")

    
    print()
    print("=" * 72)
    print("实验 5：报告行雏形 —— 一个 case 串多个指标（第 3 层 Suite 的预演）")
    print("=" * 72)
    metrics = [KeywordRuleMetric(threshold=6.0), ForbiddenWordMetric(threshold=2.0)]
    for idx, case in enumerate([good_case, bad_case], start=1):
        row = {}
        for mt in metrics:
            mt.measure(case)
            row[mt.name] = {"score": mt.score, "passed": mt.success}
        print(f"样本{idx}: {row}")
    print("↑ run_s0_batch.py L283-303 每个 for 迭代干的就是这件事")

    # ----------------------------------------------------------------
    print()
    print("=" * 72)
    print("通关自测")
    print("=" * 72)
    print("Q1: 新评审维度来了，一个『契约式指标』你只需要写哪三件事？")
    print("Q2: 为什么 success 不能由调用方统一按 score >= threshold 算？")
    print("Q3: S0RuleFilter 不走 measure 契约，代价是什么？什么时候值得走契约？")


if __name__ == "__main__":
    main()