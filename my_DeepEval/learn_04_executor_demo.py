r"""
learn_04_executor_demo.py —— deepeval 执行层全解剖：执行器 / 数据容器 / 结果对象

学习目标（分两幕）——
  第一幕 · 执行器怎么跑一批（实验 1~9）
      1. evaluate() 到底替你做了主循环里的哪几件事？（遍历 / 并发 / 容错 / 汇总 / 落盘）
      2. 并发是从哪来的？为什么 max_concurrent=1 就退回串行？（信号量实证）
      3. 为什么 a_generate 写成阻塞版，并发会瞬间失效？（给计时数字，不只是讲道理）

  第二幕 · 三个模块逐个摸（实验 10~12）
      4. deepeval.dataset    —— EvaluationDataset / Golden 到底装什么？和 list 什么关系？
      5. deepeval.evaluate   —— 一个函数 + 4 个配置类 + 内部执行器，模块怎么分层？
      6. evaluate/types.py   —— EvaluationResult / TestResult / MetricData 三兄弟 + 怎么序列化

对照物：
  你的手写主循环： eval_scripts_method/run_s0_batch.py:236-316
                   （for + tqdm + 自己维护计数器 + 自己 append 结果 dict）
  deepeval 执行器： deepeval.evaluate()
        evaluate/execute/e2e.py:501      asyncio.Semaphore(async_config.max_concurrent)
        evaluate/configs.py              AsyncConfig / DisplayConfig / CacheConfig / ErrorConfig
  deepeval 数据层： deepeval/dataset/
        dataset.py:91                    EvaluationDataset（容器：goldens + test_cases）
        golden.py:181                    Golden（原始样本：期望有，实际回答可缺）
        utils.py:128                     convert_goldens_to_test_cases()（Golden → TestCase）
  deepeval 结果层： evaluate/types.py:10-35   TestResult / EvaluationResult
                   deepeval/test_run/api.py   MetricData（每个指标一条）

⚠️ 本脚本用「0 成本假评委」，不联网、不花钱、不需要 API Key。
   为什么能这么学？因为执行器只跟「指标对象」打交道，指标后面接真模型还是假模型，
   执行器完全不管 —— 这就是分层的好处。想换成真 DeepSeek 评委，
   把 make_metric(model=...) 换成 learn_02_geval_demo.py 里的 DeepSeekJudge 即可，其余一行不用改。

🚀 运行：cd d:\LlamaFactory\my_DeepEval && python learn_04_executor_demo.py
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ======================================================================
# 第 0 步：两个 Windows 环境补丁（不是知识点，但不打就跑不起来）
# ======================================================================
# ① 中文 Windows 控制台默认 GBK，而 deepeval 的富文本报告里有 ⚠ 🎉 ❤ 这类字符，
#    写不进去 → UnicodeEncodeError，整个 evaluate() 直接崩（实测会在 wrap_up_test_run 炸）。
#    reconfigure 只改"编不出来的字符怎么办"，不改编码本身，中文照常显示。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="backslashreplace")
    except Exception:
        pass

# ② 这两行必须在 import deepeval 之前：一个关遥测，一个关"跑完问你要不要 deepeval inspect"
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_NO_INSPECT_PROMPT", "1")

import inspect
from dataclasses import fields

from deepeval import evaluate
from deepeval.evaluate.types import EvaluationResult, TestResult
from deepeval.evaluate.configs import (
    AsyncConfig,
    CacheConfig,
    DisplayConfig,
    ErrorConfig,
)
from deepeval.dataset.utils import convert_goldens_to_test_cases
from deepeval.dataset import EvaluationDataset, Golden

from deepeval.metrics import GEval
from deepeval.models.base_model import DeepEvalBaseLLM

from deepeval.test_case import LLMTestCase, SingleTurnParams

from deepeval.test_run import MetricData

DELAY = 0.4          # 假评委每次"思考"耗时（秒），模拟真实网络往返，方便看并发效果
LOW_MARK = "（低分标记）"


# ======================================================================
# 第 1 步：0 成本假评委 —— 执行器实验的"可控发动机"
# ======================================================================
class FakeJudge(DeepEvalBaseLLM):
    """
    和 learn_02_geval_demo.py 的 DeepSeekJudge 接口完全一样，只是不发 HTTP。

    两轮怎么区分？deepeval 调 a_generate_with_schema(prompt, schema=...) 时会把
    schema 当参数传进来：
        轮1 → gschema.Steps        → 必须回 {"steps": [...]}
        轮2 → gschema.ReasonScore  → 必须回 {"reason": "...", "score": 8}
    所以这里靠 schema 的类名分流，比"猜 prompt 内容"稳。

    ⭐ 关键：generate 用 time.sleep（阻塞），a_generate 用 await asyncio.sleep（让位）。
       这一行的差别，就是后面实验 3 和实验 7 时间差好几倍的根源。
    """

    def __init__(self, delay: float = DELAY):
        self.delay = delay

    def load_model(self):
        return None                       # 云端/假模型都不需要真 load

    def _respond(self, prompt: str, schema) -> str:
        if "Steps" in getattr(schema, "__name__", ""):
            return json.dumps(
                {"steps": ["检查是否给出定义", "检查是否分点作答", "检查是否举了具体例子"]},
                ensure_ascii=False,
            )
        low = LOW_MARK in prompt
        return json.dumps(
            {
                "reason": "假评委评语：作答过于简略" if low else "假评委评语：结构清晰",
                "score": 2.0 if low else 8.0,   # 10 分制；deepeval 会自己归一化成 0.2 / 0.8
            },
            ensure_ascii=False,
        )

    def generate(self, prompt: str, schema=None, **kwargs) -> str:
        time.sleep(self.delay)            # ← 同步阻塞：整个线程原地不动
        return self._respond(prompt, schema)

    async def a_generate(self, prompt: str, schema=None, **kwargs) -> str:
        await asyncio.sleep(self.delay)   # ← 异步让位：等待期间别人可以继续跑
        return self._respond(prompt, schema)

    def get_model_name(self) -> str:
        return "FakeJudge(0成本)"




# ======================================================================
# 第 2 步：测试数据 —— 6 条用例（对应你题库里的 6 道题）
# ======================================================================
RAW_CASES = [
    ("q1", "请解释 SLAM 是什么，以及它在移动机器人中的核心作用。", "SLAM 是同步定位与建图。"),
    ("q2", "ROS 中 topic 和 service 的区别是什么？",
     "1) topic 是异步发布订阅，2) service 是同步请求响应，3) topic 适合高频数据流，service 适合一次性调用。"),
    ("q3", "PID 三个参数分别起什么作用？",
     "P 管响应速度，I 消稳态误差，D 抑制超调；调参一般先 P 再 I 后 D。"),
    ("q4", "解释一下卡尔曼滤波的核心思想。", "卡尔曼滤波就是滤波。" + LOW_MARK),
    ("q5", "移动机器人常见定位方案有哪些？",
     "1) 激光 SLAM（GMapping/Cartographer），2) 视觉 SLAM（ORB-SLAM/VINS），3) 二维码/UWB 辅助定位。"),
    ("q6", "如何评估一个 SLAM 系统的精度？",
     "常用 ATE/RPE 指标，配合真值轨迹（动捕/RTK）对比；还会看回环检测成功率与建图一致性。"),
]

CASES = [
    LLMTestCase(
        name=qid,                     # ⭐ 起名很重要：结果里的 TestResult.name 就是它
        input=q,                      #    不起名 → 只能看到 test_case_0/1/2…
        actual_output=ans,
    )
    for qid, q, ans in RAW_CASES
]

STEPS = ["检查是否给出定义", "检查是否分点作答", "检查是否举了具体例子"]

 
 
# -> GEval：返回值是 GEval 实例
def make_metric(judge=None, with_steps: bool = True) -> GEval:
    """
    每次新建一个 GEval 实例 —— 这点很关键，实验 8 会讲为什么不能复用。

    with_steps=True：显式埋伏评分步骤 → 执行器跳过轮1，只有 1 次评委调用/条
    with_steps=False：让 GEval 自己生成步骤 → 2 次调用/条（learn_02_geval_demo.py 的默认行为）
    """
    return GEval(
        name="面试标准分_执行器版",
        criteria=(
            "你是一名 AI 与机器人领域的资深面试官，请从"
            "①答题框架 ②专业话术 ③题型范式 ④答题策略 四个维度给候选人的回答打分，满分 10 分。"
        ),
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=STEPS if with_steps else None,
        threshold=0.6,                             # 0-1 量纲，0.6 即 10 分制 6 分（learn_02_geval_demo.py 的坑）
        model=judge or FakeJudge(),
    )


def run_evaluate(metrics, cases, max_concurrent=20, quiet=True,
                 ignore_errors=True, results_folder=None):
    """
    把 evaluate() 的 4 个配置对象一次性讲清楚：
      AsyncConfig   —— 并发发动机（max_concurrent 就是车道数）
      DisplayConfig —— 报告怎么打、结果要不要落盘
      CacheConfig   —— 断点续跑（write_cache 关掉免得污染工作区）
      ErrorConfig   —— 单条出错是抛出来还是记下来继续
    quiet=True 时把 deepeval 自己那套富文本报告临时吞掉，只留我们自己的计时打印。
    """
    display = DisplayConfig(
        print_results=not quiet,
        show_indicator=False,          # 不显示进度条/转圈
        inspect_after_run=False,       # 不弹 "deepeval inspect" 询问
        results_folder=results_folder,
    )
    kwargs = dict(
        test_cases=cases,
        metrics=metrics,
        async_config=AsyncConfig(max_concurrent=max_concurrent),
        display_config=display,
        cache_config=CacheConfig(write_cache=False),
        error_config=ErrorConfig(ignore_errors=ignore_errors),
    )
    if quiet:
        with redirect_stdout(io.StringIO()):   # deepeval 的 Console 是动态取 sys.stdout 的
            return evaluate(**kwargs)
    return evaluate(**kwargs)


print("=" * 78)
print("执行器层 Demo：主循环 / 并发 / 结果对象 —— 全部用 0 成本假评委")
print(f"（每次评委调用固定 sleep {DELAY}s，纯为让计时差异可见）")
print("=" * 78)


# ======================================================================
# 实验 1：最小单元 —— measure() 一次只跑"一条"
# ======================================================================
print()
print("=" * 78)
print("实验 1：measure() —— 执行器的最小单元，一次只处理 1 条用例")
print("=" * 78)
_m = make_metric(with_steps=False)          # 故意不传 steps：让它跑满两轮
_t0 = time.perf_counter()
_m.measure(CASES[0], _show_indicator=False)
_dt = time.perf_counter() - _t0
print(f"1 条用例耗时 {_dt:.2f}s（两轮 × {DELAY}s = {2 * DELAY:.1f}s，对得上说明轮1轮2都跑了）")
print(f"   score={_m.score:.3f}  success={_m.success}  threshold={_m.threshold}")
print(f"   轮1 生成的 evaluation_steps = {_m.evaluation_steps}")
print("   ↑ 注意：steps 被写回了指标实例本身 —— 这就是实验 8 那个坑的伏笔")
print()
print("结论：measure() 只解决『一条怎么判』，它不会帮你遍历、不会并发、不会汇总。")
print("      这就是为什么你 run_s0_batch.py 里要自己写 for 循环。")


# ======================================================================
# 实验 2：手写主循环 —— 复刻 run_s0_batch.py 的 for 循环（串行基线）
# ======================================================================
print()
print("=" * 78)
print("实验 2：手写主循环（串行基线）—— 复刻 run_s0_batch.py:236-316")
print("=" * 78)

metric = make_metric(with_steps=True)       # 显式 steps：每条只调 1 次评委，计时才干净
hand_rows = []
_t0 = time.perf_counter()
for case in CASES:                          # ← 你项目里的那个 for
    metric.measure(case, _show_indicator=False)
    hand_rows.append({
        "name": case.name,
        "score": round(float(metric.score), 3),
        "success": bool(metric.success),
    })
serial_elapsed = time.perf_counter() - _t0

print(f"{len(CASES)} 条用例，串行耗时 {serial_elapsed:.2f}s"
      f"（理论 {len(CASES)} × {DELAY}s = {len(CASES) * DELAY:.1f}s）")
print("你自己的结果表（等价于 per_question_results）：")
for row in hand_rows:
    flag = "PASS" if row["success"] else "FAIL"
    print(f"   {row['name']:<4} score={row['score']:<6} {flag}")
print(f"手算通过率 = {sum(r['success'] for r in hand_rows)}/{len(hand_rows)} "
      f"= {sum(r['success'] for r in hand_rows) / len(hand_rows):.2%}")


# ======================================================================
# 实验 3：evaluate() —— 官方执行器，同样的 6 条，看它做了什么
# ======================================================================
print()
print("=" * 78)
print("实验 3：evaluate() 官方执行器 —— 同样的 6 条用例")
print("=" * 78)
print("下面这段报告是 deepeval 自己打的（不是我们 print 的）：")
print("-" * 78)

_t0 = time.perf_counter()
result = run_evaluate([make_metric(with_steps=True)], CASES,
                      max_concurrent=20, quiet=False)
concurrent_elapsed = time.perf_counter() - _t0

print("-" * 78)
print(f"并发耗时 {concurrent_elapsed:.2f}s vs 手写主循环 {serial_elapsed:.2f}s "
      f"→ 加速 {serial_elapsed / max(concurrent_elapsed, 0.01):.1f}x")
print("（看到 \\u2705 / \\u274c 这种转义串别慌：GBK 控制台显示不了 emoji，字符没错，不影响结果）")
print()
print("你一个 for 循环都没写，但下面这些事全被做完了：")
print("   ① 遍历 6 条用例          ② 用信号量并发调度")
print("   ③ 每条结果写进对象        ④ 算通过率并打印报告")
print("   ⑤ 整轮结果落盘到 .deepeval/.latest_run_full.json")


# ======================================================================
# 实验 4：并发度旋钮 max_concurrent
# ======================================================================
print()
print("=" * 78)
print("实验 4：max_concurrent 就是『车道数』—— 调成 1 立刻退回串行")
print("=" * 78)
print("源码就是这一行（evaluate/execute/e2e.py:501）：")
print("    semaphore = asyncio.Semaphore(async_config.max_concurrent)")
print()

_t0 = time.perf_counter()
run_evaluate([make_metric(with_steps=True)], CASES, max_concurrent=1)
mc1_elapsed = time.perf_counter() - _t0

_t0 = time.perf_counter()
run_evaluate([make_metric(with_steps=True)], CASES, max_concurrent=3)
mc3_elapsed = time.perf_counter() - _t0

print(f"max_concurrent=1  → {mc1_elapsed:.2f}s（≈ 手写主循环，6 条排队）")
print(f"max_concurrent=3  → {mc3_elapsed:.2f}s（分 2 批跑）")
print(f"max_concurrent=20 → {concurrent_elapsed:.2f}s（一批跑完）")
print()
print("注意：不是越大越好 —— 真实 API 有并发上限，20 条同时打 DeepSeek 大概率 429。")
print("   生产上一般设 3~8，配合 tenacity 退避。")


# ======================================================================
# 实验 5：解剖 EvaluationResult —— 你手写的 dict 变成了什么
# ======================================================================
print()
print("=" * 78)
print("实验 5：跑完的结果长什么样 —— EvaluationResult 三层结构")
print("=" * 78)
print("  EvaluationResult")
print("   └─ .test_results: List[TestResult]        ← 一条用例一个")
print("        ├─ .name / .success / .index")
print("        └─ .metrics_data: List[MetricData]   ← 这条用例的每个指标一个")
print("             └─ .name .score .threshold .success .reason .error ...")
print()

print(f"result 类型            : {type(result).__name__}")
print(f"result.test_results    : {len(result.test_results)} 条")
print(f"result.test_run_id     : {result.test_run_id}")
print(f"result.confident_link  : {result.confident_link}（没登录 Confident AI 就是 None）")
print()
print("逐条拆开看：")
print(f"   {'name':<4} {'success':<8} {'score':<7} {'threshold':<10} {'指标名':<22} reason")
for tr in result.test_results:
    md = tr.metrics_data[0]
    print(f"   {tr.name:<4} {str(tr.success):<8} {md.score:<7} {md.threshold:<10} "
          f"{md.name:<22} {str(md.reason)[:16]}")

md0 = result.test_results[0].metrics_data[0]
print()
print("MetricData 的全部字段（对照你手写 sem_result 的键）：")
for field in type(md0).model_fields:
    print(f"   {field:<18} = {getattr(md0, field)!r}"[:110])

print()
print("两个容易踩的点：")
print("   ① md.name 是 '面试标准分_执行器版 [GEval]' —— deepeval 自动加了 [GEval] 后缀")
print("   ② md.score 已是 0-1 归一化值：假评委给 8/10 → 这里 0.8；给 2/10 → 0.2")
print("      （想恢复 10 分制：md.score * 10，和 learn_02_geval_demo.py 那个坑是同一件事）")


# ======================================================================
# 实验 6：容错 —— 一条崩了，整批要不要陪葬？
# ======================================================================
print()
print("=" * 78)
print("实验 6：ErrorConfig.ignore_errors —— 单条崩了，整批陪不陪葬")
print("=" * 78)


class BoomJudge(FakeJudge):
    """故意让评委炸掉，模拟 API 报错 / 输出非法 JSON 的真实场景。"""

    def generate(self, prompt, schema=None, **kwargs) -> str:
        raise RuntimeError("评委 API 挂了")

    async def a_generate(self, prompt, schema=None, **kwargs) -> str:
        raise RuntimeError("评委 API 挂了")


try:
    run_evaluate([make_metric(BoomJudge())], CASES[:2], quiet=True, ignore_errors=False)
except Exception as e:
    print(f"ignore_errors=False → 直接抛出 {type(e).__name__}: {e}")
    print("                      整批中断，一条都拿不到 —— CI 里想要这个行为")

boom_res = run_evaluate([make_metric(BoomJudge())], CASES[:2], quiet=True, ignore_errors=True)
print(f"ignore_errors=True  → 没抛，照常返回 {len(boom_res.test_results)} 条结果")
tr = boom_res.test_results[0]
print(f"                      该条 success={tr.success}，"
      f"metric.error={str(tr.metrics_data[0].error)[:30]!r}")
print()
print("对照你的 run_s0_batch.py：你在每条外面套了 try/except 并把失败记成")
print("infra_failed_ids —— 等价于 ignore_errors=True + 自己统计。执行器原生就有这功能。")



class BlockingFakeJudge(FakeJudge):
    """实验 7 专用：把异步接口写成"转调同步"，复刻 learn_02_geval_demo.py 里 DeepSeekJudge 的写法。"""

    async def a_generate(self, prompt: str, schema=None, **kwargs) -> str:
        return self.generate(prompt, schema)   # ← 就这一行，让并发失效

# ======================================================================
# 实验 7：把 a_generate 写成阻塞版，并发当场失效（数字实证）
# ======================================================================
print()
print("=" * 78)
print("实验 7：a_generate 里调同步 generate —— 并发被吃掉多少？")
print("=" * 78)
print("这正是 learn_02_geval_demo.py 里 DeepSeekJudge 的写法：")
print("    async def a_generate(self, prompt): return self.generate(prompt)")
print()

_t0 = time.perf_counter()
run_evaluate([make_metric(BlockingFakeJudge(), with_steps=True)], CASES, max_concurrent=20)
blocking_elapsed = time.perf_counter() - _t0

print(f"真异步版 a_generate : {concurrent_elapsed:.2f}s   ← await asyncio.sleep，让出事件循环")
print(f"阻塞版   a_generate : {blocking_elapsed:.2f}s   ← time.sleep 卡死单线程事件循环")
print(f"差 {blocking_elapsed / max(concurrent_elapsed, 0.01):.1f} 倍。max_concurrent=20 白设了。")
print()
print("原因：asyncio 是单线程。同步 POST 期间事件循环停摆，20 个协程只能排队。")
print("      信号量给了 20 个车位，但只有一个司机在开车。")


# ======================================================================
# 实验 8：隐式缓存 —— evaluation_steps 会被写回实例（坑）
# ======================================================================
print()
print("=" * 78)
print("实验 8：同一个指标实例连续 measure —— 轮1 只跑一次（隐式缓存）")
print("=" * 78)
_cache_metric = make_metric(with_steps=False)          # 不传 steps：本该每条都跑轮1
print(f"跑之前 evaluation_steps = {_cache_metric.evaluation_steps}")
_t0 = time.perf_counter()
for case in CASES[:3]:
    _cache_metric.measure(case, _show_indicator=False)
_cache_elapsed = time.perf_counter() - _t0
print(f"3 条耗时 {_cache_elapsed:.2f}s（理论 3×2×{DELAY}={3 * 2 * DELAY:.1f}s）")
print(f"跑之后 evaluation_steps = {_cache_metric.evaluation_steps}")
print()
print("读出来的数字说明：轮1 实际只跑了 1 次 ——")
print("  第 1 条 = 轮1 + 轮2，第 2、3 条 = 只剩轮2。")
print("  好处：省一半钱；坏处：语义悄悄变了（步骤只由第 1 条用例生成，后面全吃它）。")
print()
print("所以：想省钱又想可控 → 显式传 evaluation_steps（实验 2~7 都是这么做的）；")
print("      想每条用例独立生成步骤 → 每条新建一个 GEval 实例（evaluate() 内部就是逐个复制）。")


# ======================================================================
# 实验 9：结果落盘 —— 别再用 print 当报告
# ======================================================================
print()
print("=" * 78)
print("实验 9：结果落盘 —— DisplayConfig(results_folder=...)")
print("=" * 78)
out_dir = PROJECT_ROOT / "outputs" / "executor_demo"
out_dir.mkdir(parents=True, exist_ok=True)
for _old in out_dir.glob("test_run_*.json"):
    _old.unlink(missing_ok=True)

run_evaluate([make_metric(with_steps=True)], CASES[:2], max_concurrent=5,
             quiet=True, results_folder=str(out_dir))
written = sorted(p.name for p in out_dir.glob("test_run_*.json"))
if written:
    print(f"已写出 {len(written)} 个文件到 {out_dir}")
    for name in written:
        print(f"   {name}（{ (out_dir / name).stat().st_size / 1024:.1f} KB）")
    print()
    print("这个 JSON 就是整轮的 TestRun：用例、指标、分数、评语、耗时全在里面，")
    print("可以直接喂给 pandas / 你的报表脚本，不用再自己拼 per_question_results。")
else:
    print("这次没写出文件（当前本地存储后端可能是 sqlite 模式），")
    print("但 .deepeval/ 下一定有最新一轮的快照，可直接用 `deepeval inspect` 查看。")


# ######################################################################
# 第二幕：把三个模块一个个摸清楚
#   A. deepeval.dataset   —— 数据从哪来（EvaluationDataset / Golden）
#   B. deepeval.evaluate  —— 跑的那一层（函数 + 4 个配置 + 执行器）
#   C. evaluate/types.py  —— 结果那一层（EvaluationResult / TestResult / MetricData）
# ######################################################################


# ======================================================================
# 实验 10：deepeval.dataset —— EvaluationDataset 到底是什么
# ======================================================================
print()
print("=" * 78)
print("实验 10：deepeval.dataset —— 数据容器（EvaluationDataset / Golden）")
print("=" * 78)

ds = EvaluationDataset()
print(f"新建空数据集：ds.test_cases={ds.test_cases}   ds.goldens={ds.goldens}")
print("它的全部字段（下划线开头的都是内部存储）：")
print("   " + ", ".join(f.name for f in fields(EvaluationDataset)))
print()

# ① Golden：只描述“期望”，不要求有被测模型的实际回答
#    相当于你 jsonl 里的“题目 + 参考答案”，但回答还没采到
# ② TestCase：现成的、带实际回答的样本（你的 build_test_case 产物）
ds.add_golden(
    Golden(
        name="q_slam_golden",
        input="请解释 SLAM 是什么。",
        expected_output="SLAM 是定位与建图同时进行，是自主导航的基础。",
        actual_output="SLAM 是同步定位与建图，是移动机器人自主导航的基础能力。",
    )
)
ds.add_test_case(
    LLMTestCase(
        name="q_pid",
        input="PID 三个参数分别起什么作用？",
        actual_output="P 管响应速度，I 消稳态误差，D 抑制超调。",
    )
)
print(f"add 完以后：ds.goldens    = {[g.name for g in ds.goldens]}")
print(f"              ds.test_cases = {[t.name for t in ds.test_cases]}")
print()
print("注意（第一个坑）：golden 不会自动变成 test_case！")
print("   add_golden() 只是塞进 goldens 列表，而 evaluate() 只认 test_cases ——")
print("   直接跑会静静少掉这一条（不报错，最危险）。")

# ③ Golden → TestCase 的官方转换器
converted = convert_goldens_to_test_cases(ds.goldens)
print()
print(f"用 convert_goldens_to_test_cases(ds.goldens) 转出 {len(converted)} 条：")
for tc in converted:
    print(f"   {tc.name:<14} input={str(tc.input)[:14]}...  "
          f"actual_output={str(tc.actual_output)[:20]}...")

# ④ evaluate() 不收 dataset 本身
print()
print("第二个坑：evaluate(test_cases=ds) 会怎样？")
try:
    evaluate(test_cases=ds, metrics=[])
except Exception as e:
    print(f"   {type(e).__name__}: {e}")
    print("   ↑ 它只认 list，不认容器，必须自己拆 .test_cases")

# ⑤ push / pull 是“云端同步”，不是本地功能
print()
print("第三个认知：push/pull 是连 Confident AI 云端用的，本地没 key 就直接报错：")
for _fn in ("push", "pull"):
    try:
        getattr(ds, _fn)("tmp_demo")
        print(f"   {_fn}() → 成功（说明你已经 deepeval login 过了）")
    except Exception as e:
        print(f"   {_fn}() → {type(e).__name__}: {str(e)[:56]}...")

# ⑥ ds.evaluate 是 agent/task 层，不是 metric 层
print()
print("第四个认知：EvaluationDataset 自己也有 evaluate()，但签名是：")
print(f"   {inspect.signature(EvaluationDataset.evaluate)}")
print("   ↑ 收的是 Task（agent 任务级评测），和你用的 metric 级 evaluate() 不是一回事。")

# ⑦ 正确用法：容器装 → 拆成 list → 喂执行器
all_cases = ds.test_cases + converted
print()
print(f"正确姿势：拆成 list 再喂执行器，共 {len(all_cases)} 条")
dataset_result = run_evaluate([make_metric(with_steps=True)], all_cases, max_concurrent=5)
print(f"   → 拿回 {len(dataset_result.test_results)} 条："
      f"{[tr.name for tr in dataset_result.test_results]}")
print()
print("小结：EvaluationDataset = 带云端能力的 list 包装。")
print("      纯本地评测：List[LLMTestCase] 就够（前面 9 个实验就是这么干的）。")
print("      要用 Confident AI 数据集 / Golden 管理 / agent 评测 → 才需要它。")


# ======================================================================
# 实验 11：deepeval.evaluate —— 这一层到底是什么结构
# ======================================================================
print()
print("=" * 78)
print("实验 11：deepeval.evaluate 模块地图 —— 1 个函数 + 4 个配置 + 执行器")
print("=" * 78)
print("""
deepeval/
├─ __init__.py          evaluate / assert_test / compare 三个入口从这里 re-export
└─ evaluate/
   ├─ evaluate.py       evaluate() 函数本体（签名、校验、调度、收尾）
   ├─ configs.py        AsyncConfig / DisplayConfig / CacheConfig / ErrorConfig
   ├─ execute/e2e.py    Semaphore(max_concurrent) + 逐条执行（真正的主循环）
   ├─ types.py          EvaluationResult / TestResult（结果长什么样）
   ├─ console_report.py 终端那张表格
   └─ api.py            往 Confident AI 上报（本地跑不用管）""")

print()
print("① 真实签名（不抄文档，直接 inspect）：")
print(f"   evaluate 来自：{evaluate.__module__}")
for _name, _p in inspect.signature(evaluate).parameters.items():
    _def = "必填" if _p.default is inspect._empty else repr(_p.default)[:48]
    print(f"     {_name:<22} = {_def}"[:112])

print()
print("② 4 个配置类，字段与默认值全在这：")
for _cls in (AsyncConfig, DisplayConfig, CacheConfig, ErrorConfig):
    print(f"   [{_cls.__name__}]")
    for _f in fields(_cls):
        print(f"      {_f.name:<24} = {_f.default!r}"[:110])

print()
print("③ evaluate() 的三种身份：")
print("   脚本入口：evaluate(test_cases=[...], metrics=[...])  → 返回 EvaluationResult")
print("   断言入口：assert_test(test_case, metrics)              → 失败抛 AssertionError（CI 用）")
print("   CLI 入口：deepeval test run tests/test_x.py            → 借 pytest 当 test suite")


# ======================================================================
# 实验 12：evaluate/types.py —— 结果三兄弟 + 序列化
# ======================================================================
print()
print("=" * 78)
print("实验 12：evaluate/types.py —— EvaluationResult / TestResult / MetricData")
print("=" * 78)

_tr = dataset_result.test_results[0]
_md = _tr.metrics_data[0]
print("先验明正身（isinstance 三重检查）：")
print(f"   整体     : {type(dataset_result).__name__:<18} EvaluationResult? "
      f"{isinstance(dataset_result, EvaluationResult)}")
print(f"   一条用例 : {type(_tr).__name__:<18} TestResult?       {isinstance(_tr, TestResult)}")
print(f"   一个指标 : {type(_md).__name__:<18} MetricData?      {isinstance(_md, MetricData)}")
print()
print("三层各自的字段（谁装谁）：")
print("   EvaluationResult : " + ", ".join(EvaluationResult.model_fields))
print("   TestResult       : " + ", ".join(f.name for f in fields(TestResult)))
print("   MetricData       : " + ", ".join(MetricData.model_fields))

print()
print("序列化：EvaluationResult 是 pydantic BaseModel → model_dump / model_dump_json 现成可用")
_json_path = PROJECT_ROOT / "outputs" / "executor_demo" / "result_object.json"
_json_path.parent.mkdir(parents=True, exist_ok=True)
_json_text = dataset_result.model_dump_json(indent=2)
_json_path.write_text(_json_text, encoding="utf-8")
print(f"   写成文件：{_json_path}（{len(_json_text)} 字符）")
print("   前 12 行预览：")
for _line in _json_text.splitlines()[:12]:
    print(f"      {_line}")

print()
print("扁平化：报表真正要的就是这种一行一条的记录（可直接 pd.DataFrame(rows)）")
_flat = []
for _tr2 in dataset_result.test_results:
    for _md2 in _tr2.metrics_data or []:
        _flat.append({
            "case": _tr2.name,
            "metric": _md2.name,
            "score_01": _md2.score,
            "score_10": None if _md2.score is None else round(_md2.score * 10, 2),
            "threshold": _md2.threshold,
            "success": _md2.success,
            "error": _md2.error,
            "reason": (_md2.reason or "")[:12],
        })
_header = ("case", "metric", "score_01", "score_10", "threshold", "success", "error", "reason")
print("   " + " | ".join(_header))
for _row in _flat:
    print("   " + " | ".join(str(_row[k]) for k in _header))

print()
print("内存对象 vs 磁盘快照，别搞混：")
print("   EvaluationResult        = 本次调用的返回值，进程退出就没了")
print("   test_run_*.json         = DisplayConfig(results_folder=...) 导出的整轮 TestRun")
print("   .deepeval/.latest_*.json = 框架自动维护的“最近一轮”快照，deepeval inspect 读它")


# ======================================================================
# 总览：执行器替你干了什么 + 三个模块各自定位
# ======================================================================
print()
print("=" * 78)
print("总览：evaluate()  vs  你手写主循环 的逐项对照")
print("=" * 78)
COMPARE = """
职责            | 你的 run_s0_batch.py 主循环        | deepeval evaluate()
----------------+------------------------------------+-------------------------------------
遍历用例        | for item in tqdm(dataset)          | 内部 asyncio + Semaphore
并发            | 无：串行，N 条 = N 次排队          | 有：max_concurrent（默认 20）
单条容错        | 自己 try/except + infra_failed     | ErrorConfig(ignore_errors=...)
通过率统计      | 自己维护 *_pass_cnt                | result.test_results 里已有 success
断点续跑        | 无：挂了从头再来、重烧钱           | CacheConfig(use_cache/write_cache)
结果结构        | 自己拼 dict + jsonl                | EvaluationResult → 可导出 JSON
报告            | 自己 print                         | 终端表格 + results_folder 落盘
"""
print(COMPARE)
print("结论：第三层不是「另一套评分逻辑」，只是把『跑一批』的脏活接过去了。")
print("      评分标准（第 2 层）和数据形状（第 1 层）原封不动。")
print("      所以你可以：手写 metric + evaluate() 混着用 —— 两者不冲突。")
print()
print("三个模块的分工，一句话各自定位：")
print("   deepeval.dataset   = 数据搬运工（本地 list 的升级版，要云端同步才必需）")
print("   deepeval.evaluate  = 调度员（并发 / 容错 / 汇总 / 报告，都在这一层）")
print("   evaluate/types.py  = 记账本（结果对象；pandas / 落盘 / CI 断言全靠它）")


# ======================================================================
# 通关自测
# ======================================================================
print()
print("=" * 78)
print("通关自测（答不出来就回炉）")
print("=" * 78)
print("Q1: measure() 一次处理几条用例？evaluate() 呢？两者能混用吗？")
print("Q2: 并发是从哪一行代码来的？把它改成 max_concurrent=1 会发生什么？")
print("Q3: result.test_results[i].metrics_data[0].score 是什么量纲？要 10 分制怎么办？")
print("Q4: 为什么 a_generate 里调同步 generate，并发会失效？信号量为什么救不了？")
print("Q5: 同一个 GEval 实例连续 measure 5 条，评委一共被调用几次？（不传 evaluation_steps）")
print("Q6: ignore_errors=True 和 False，分别在什么场景下选？")
print("Q7: EvaluationDataset 里 add_golden 的样本，为什么不会自动进 test_cases？不转会怎样？")
print("Q8: evaluate() 的 4 个配置类分别管什么？只让你改 1 个参数提速，改哪个？")
print("Q9: EvaluationResult 是内存对象，test_run_*.json 是磁盘快照 —— 各自什么时候用？")
