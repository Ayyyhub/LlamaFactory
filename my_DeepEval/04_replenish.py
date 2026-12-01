r"""
04.py —— 三个概念一次摸透（deepeval.dataset / deepeval.evaluate / evaluate/types.py）
全部用 0 成本假评委：10 条数据、不发网络、不需要 API Key。

  实验 10  dataset  : 10 条数据里 5 个 Golden + 5 个 TestCase，看容器怎么装、怎么丢
  实验 11  evaluate : 4 个配置逐个做实验（Async / Display / Cache / Error）
  实验 12  types    : 10 条结果的逐条解剖、序列化、扁平化成报表行

🚀 cd d:\LlamaFactory\my_DeepEval && python 04.py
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
from deepeval.test_run.test_run import TestRunResultDisplay   # DisplayConfig.display_option 用

DELAY = 0.4                # 假评委每次"思考"耗时（秒），模拟网络往返，让计时差异可见
LOW_MARK = "（低分标记）"    # 出现在 prompt 里 → 假评委给 2 分
BOOM_MARK = "BOOM"         # 出现在 prompt 里 → 假评委抛异常（ErrorConfig 实验用）


# ======================================================================
# 第 0 步（续）：0 成本假评委 + 指标工厂 + evaluate 包装 —— 实验 10~12 全靠它们
# ======================================================================
class FakeJudge(DeepEvalBaseLLM):
    """
    和 learn_02_geval_demo.py 的 DeepSeekJudge 接口完全一样，只是不发 HTTP。

    两轮怎么区分？deepeval 调 a_generate_with_schema(prompt, schema=...) 时会把
    schema 当参数传进来：
        轮1 → gschema.Steps        → 必须回 {"steps": [...]}
        轮2 → gschema.ReasonScore  → 必须回 {"reason": "...", "score": 8}
    所以这里靠 schema 的类名分流，比"猜 prompt 内容"稳。

    generate 用 time.sleep（阻塞），a_generate 用 await asyncio.sleep（让位）。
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
        if BOOM_MARK in prompt:           # 实验 11.4 用：让评委抛异常
            raise RuntimeError("评委 API 挂了")
        return self._respond(prompt, schema)

    async def a_generate(self, prompt: str, schema=None, **kwargs) -> str:
        await asyncio.sleep(self.delay)   # ← 异步让位：等待期间别人可以继续跑
        if BOOM_MARK in prompt:
            raise RuntimeError("评委 API 挂了")
        return self._respond(prompt, schema)

    def get_model_name(self) -> str:
        return "FakeJudge(0成本)"


STEPS = ["检查是否给出定义", "检查是否分点作答", "检查是否举了具体例子"]


def make_metric(judge=None, params=None) -> GEval:
    """
    显式传 evaluation_steps → 执行器跳过轮1，只有 1 次评委调用/条，计时才干净。
    params 留个口子：实验 11.4 要造一个"需要 retrieval_context"的指标。
    """
    return GEval(
        name="面试标准分_执行器版",
        criteria=(
            "你是一名 AI 与机器人领域的资深面试官，请从"
            "①答题框架 ②专业话术 ③题型范式 ④答题策略 四个维度给候选人的回答打分，满分 10 分。"
        ),
        evaluation_params=params or [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=STEPS,
        threshold=0.6,                             # 0-1 量纲，0.6 即 10 分制 6 分
        model=judge or FakeJudge(),
    )


def ev(cases, metrics=None, *, concurrent=20, run_async=True, throttle=0,
       display=None, cache=None, error=None):
    """
    统一入口：只想看哪个配置，就传哪个；其余走默认。
    返回 (result, 耗时秒, 被吞掉的终端文本) —— 文本留着给 DisplayConfig 实验看。
    """
    display = display or DisplayConfig(
        print_results=False, show_indicator=False, inspect_after_run=False)
    buf = io.StringIO()
    t0 = time.perf_counter()
    with redirect_stdout(buf):            # deepeval 的 Console 动态取 sys.stdout，所以能吞掉
        result = evaluate(
            test_cases=cases,
            metrics=metrics or [make_metric()],
            async_config=AsyncConfig(run_async=run_async, throttle_value=throttle,
                                     max_concurrent=concurrent),
            display_config=display,
            cache_config=cache or CacheConfig(write_cache=False),
            error_config=error or ErrorConfig(ignore_errors=True),
        )
    return result, time.perf_counter() - t0, buf.getvalue()


# 10 条数据：q04 故意答错（带 LOW_MARK）→ 通过率 9/10，好观察 FAIL 的样子
QUIZ = [
    ("q01", "请解释 SLAM 在移动机器人里起什么作用？",
     "SLAM 同时完成定位与建图：一边用地图定位自己，一边用位姿建图，是自主导航的基础。"),
    ("q02", "PID 三个参数分别起什么作用？",
     "P 管响应速度，I 消除稳态误差，D 抑制超调。"),
    ("q03", "什么是手眼标定？为什么必须做？",
     "手眼标定求解相机与机械臂基座（或末端）的相对位姿，不做就无法把图像坐标映射到机器人坐标。"),
    ("q04", "YOLO 和 R-CNN 在工程选型上怎么取舍？",
     "（低分标记）YOLO 更快，R-CNN 更准，看情况选。"),
    ("q05", "ROS2 里 topic 和 service 有什么区别？",
     "topic 是一对多异步发布订阅，service 是一对一同步请求应答。"),
    ("q06", "ROS2 里 component 解决了什么问题？",
     "把节点编译成共享库，同一进程内零拷贝通信，减少进程数和序列化开销。"),
    ("q07", "如何用 PCL 做点云地面分割？",
     "先降采样，再用 RANSAC 拟合平面并剔除内点，剩下的就是非地面点。"),
    ("q08", "AGV 路径规划为什么常用 A* 而不是 Dijkstra？",
     "A* 加启发函数剪掉大量无用扩展，同样最优解下降搜索规模。"),
    ("q09", "什么是阻抗控制？和力位混合控制的区别？",
     "阻抗控制把末端等效为弹簧阻尼系统，调刚度；力位混合控制把空间正交分解为力控方向和位控方向。"),
    ("q10", "多传感器融合里为什么要做时间同步？",
     "不同频率的传感器如果不时间对齐，位姿和观测就对不上，融合结果必然漂。"),
]


def quiz_cases(n: int = 10) -> list[LLMTestCase]:
    return [LLMTestCase(name=qid, input=q, actual_output=a) for qid, q, a in QUIZ[:n]]


# ######################################################################
# ######################################################################
# 实验 10：deepeval.dataset —— 数据容器（10 条数据 = 5 Golden + 5 TestCase）
# ######################################################################
# ######################################################################
print("=" * 78)
print("实验 10：deepeval.dataset —— EvaluationDataset 怎么装 10 条数据")
print("=" * 78)

ds = EvaluationDataset()
print(f"空容器：test_cases={ds.test_cases}  goldens={ds.goldens}")
print("EvaluationDataset 字段：" + ", ".join(f.name for f in fields(EvaluationDataset)))

# 前 5 条 → golden（只有题干 + 参考答案）；后 5 条 → test_case（题干 + 模型回答）
for qid, q, a in QUIZ[:5]:
    ds.add_golden(Golden(name=f"g_{qid}", input=q, expected_output=a, actual_output=a))
for qid, q, a in QUIZ[5:]:
    ds.add_test_case(LLMTestCase(name=qid, input=q, actual_output=a))

print()
print(f"ds.goldens    ({len(ds.goldens)}) = {[g.name for g in ds.goldens]}")
print(f"ds.test_cases ({len(ds.test_cases)}) = {[t.name for t in ds.test_cases]}")
print(f"Golden 字段（{len(Golden.model_fields)} 个，pydantic 模型）："
      + ", ".join(Golden.model_fields))

# 坑 0：Golden.actual_output 允许为空 —— 转成 TestCase 就是 None，GEval 判不了
_g = Golden(name="g_q06_noans", input=QUIZ[5][1], expected_output=QUIZ[5][2])
print(f"坑 0：Golden(actual_output=None) → 转换后 actual_output="
      f"{convert_goldens_to_test_cases([_g])[0].actual_output!r}（缺实际回答 → 判不了）")

# 坑 1：golden 不进 test_cases —— 只跑 ds.test_cases 会静默丢一半
naive, t_naive, _ = ev(ds.test_cases)
print()
print(f"坑 1：只跑 ds.test_cases → {len(naive.test_results)} 条 "
      f"{[t.name for t in naive.test_results]}（{t_naive:.2f}s）")
print("      5 个 golden 全被丢掉，而且不报错 —— 最危险的坑")

# 坑 2：evaluate() 不收容器本身
try:
    evaluate(test_cases=ds, metrics=[])
except Exception as e:
    print(f"坑 2：evaluate(test_cases=ds) → {type(e).__name__}: {e}")

# 正确姿势：Golden → TestCase，拼成 10 条再喂
converted = convert_goldens_to_test_cases(ds.goldens)
all_cases = ds.test_cases + converted
result10, t10, _ = ev(all_cases)
pass_cnt = sum(1 for tr in result10.test_results if tr.success)
print()
print(f"正确姿势：ds.test_cases({len(ds.test_cases)}) + convert({len(converted)}) = "
      f"{len(all_cases)} 条，耗时 {t10:.2f}s，通过 {pass_cnt}/{len(all_cases)}")
print(f"   结果顺序 = 输入顺序：{[tr.name for tr in result10.test_results]}")

# 坑 3：push/pull 是云端能力
print()
print("坑 3：ds.push / ds.pull 要 Confident AI 登录：")
for _fn in ("push", "pull"):
    try:
        getattr(ds, _fn)("tmp_demo")
        print(f"   {_fn}() → 成功（你已登录云端）")
    except Exception as e:
        print(f"   {_fn}() → {type(e).__name__}: {str(e)[:50]}...")

# 坑 4：ds.evaluate 是 agent/task 层
print()
print(f"坑 4：ds.evaluate 签名 {inspect.signature(EvaluationDataset.evaluate)}")
print("      ↑ 收 Task（agent 任务级评测），不是 metric 级 evaluate()")
print()
print("小结：EvaluationDataset = 带云端能力的 list 包装；本地评测拆成 list 喂 evaluate()。")


# ######################################################################
# ######################################################################
# 实验 11：deepeval.evaluate —— 1 个函数 + 4 个配置，逐个做实验
# ######################################################################
# ######################################################################
print()
print("=" * 78)
print("实验 11：deepeval.evaluate —— 真签名 / 模块地图 / 4 个配置实测")
print("=" * 78)

print("\n[11.0] 真签名（inspect，不是抄文档）")
print(f"   {evaluate.__module__}")
for _n, _p in inspect.signature(evaluate).parameters.items():
    _d = "必填" if _p.default is inspect._empty else repr(_p.default)[:38]
    print(f"     {_n:<20} = {_d}"[:108])
print("""
   模块地图：
     evaluate/evaluate.py     函数本体（校验 → 调度 → 收尾）
     evaluate/configs.py      4 个配置          ← 11.1~11.4
     evaluate/execute/e2e.py  真主循环（Semaphore + 逐条 create_task）
     evaluate/types.py        结果对象          ← 实验 12
     evaluate/local_store.py  results_folder 落盘 / sqlite
""")

CASES10 = quiz_cases()      # 10 条，每条 1 次评委调用 0.4s（steps 已显式给出）

# --------------------------------------------------------------- 11.1
print("[11.1] AsyncConfig —— 并发发动机：run_async / throttle_value / max_concurrent")
_, t20, _ = ev(CASES10)                          # max_concurrent 默认 20
_, t1, _ = ev(CASES10, concurrent=1)
_, tsync, _ = ev(CASES10, run_async=False)
_, tthr, _ = ev(CASES10, throttle=0.6)
print(f"   max_concurrent=20（默认）: {t20:5.2f}s   ← 10 条并行 ≈ 1 条的时间")
print(f"   max_concurrent=1         : {t1:5.2f}s   ← 10 × 0.4s 排队")
print(f"   run_async=False（同步）  : {tsync:5.2f}s   ← 走同步路径，也是 10 × 0.4s")
print(f"   throttle_value=0.6       : {tthr:5.2f}s   ← 基线 + 10 × 0.6s")
print("   throttle 不是『整批等一次』：e2e.py:695 的 await sleep 在 for 循环体内，")
print("   每条 create_task 之后等 0.6s → 限速防 429，代价是总时长线性增长")
for _kw in ({"max_concurrent": 0}, {"throttle_value": -1}):
    try:
        AsyncConfig(**_kw)
    except Exception as e:
        print(f"   AsyncConfig(**{_kw}) → {type(e).__name__}: {e}")

# --------------------------------------------------------------- 11.2
print("\n[11.2] DisplayConfig —— 报告 / 落盘：print_results / display_option / results_* / file_type")
_d_off = DisplayConfig(print_results=False, show_indicator=False, inspect_after_run=False)
_d_on = DisplayConfig(print_results=True, show_indicator=False, inspect_after_run=False)
_, _, txt_off = ev(CASES10[:4], display=_d_off)
_, _, txt_on = ev(CASES10[:4], display=_d_on)
print(f"   print_results=False → 捕获 {len(txt_off):4d} 字符 / {len(txt_off.splitlines()):2d} 行"
      "  ← 不是完全静默（告警/汇总仍在）")
print(f"   print_results=True  → 捕获 {len(txt_on):4d} 字符 / {len(txt_on.splitlines()):2d} 行"
      "  ← 多的是那张用例表")


def shown(report: str, cases) -> list[str]:
    return [c.name for c in cases if f"{c.name} " in report or f"{c.name}\n" in report]


for _opt in (TestRunResultDisplay.FAILING, TestRunResultDisplay.PASSING):
    _, _, _txt = ev(CASES10[:4], display=DisplayConfig(
        print_results=True, show_indicator=False, inspect_after_run=False,
        display_option=_opt))
    print(f"   display_option={_opt.name:<8} → 报告里只剩 {shown(_txt, CASES10[:4])}")

_, _, _t_trunc = ev(CASES10[:4], display=DisplayConfig(
    print_results=True, show_indicator=False, inspect_after_run=False,
    truncate_passing_cases=True))
_, _, _t_full = ev(CASES10[:4], display=DisplayConfig(
    print_results=True, show_indicator=False, inspect_after_run=False,
    truncate_passing_cases=False))
print(f"   truncate_passing_cases True/False → 报告 {len(_t_trunc)} / {len(_t_full)} 字符")

_store = PROJECT_ROOT / "outputs" / "cfg_demo"
for _p in sorted(_store.rglob("*"), reverse=True):
    if _p.is_file():
        _p.unlink(missing_ok=True)

ev(CASES10[:3], display=DisplayConfig(
    print_results=False, show_indicator=False, inspect_after_run=False,
    results_folder=str(_store), results_subfolder="round1"))
print(f"   results_folder + results_subfolder → "
      f"{[p.relative_to(_store).as_posix() for p in _store.rglob('*') if p.is_file()]}")

_md_on = _store / "md_on"
ev(CASES10[:3], display=DisplayConfig(
    print_results=True, show_indicator=False, inspect_after_run=False,
    file_type="md", file_output_dir=str(_md_on)))
print(f"   file_type='md' + print_results=True  → {[p.name for p in _md_on.glob('*')] or '没生成'}")

_md_off = _store / "md_off"
ev(CASES10[:3], display=DisplayConfig(
    print_results=False, show_indicator=False, inspect_after_run=False,
    file_type="md", file_output_dir=str(_md_off)))
print(f"   file_type='md' + print_results=False → {[p.name for p in _md_off.glob('*')] or '没生成'}"
      "（导出代码在 print_results 分支里）")

try:
    ev(CASES10[:1], display=DisplayConfig(
        print_results=True, show_indicator=False, inspect_after_run=False,
        file_type="pdf", file_output_dir=str(_store)))
except Exception as e:
    print(f"   file_type='pdf' → {type(e).__name__}: {e}")

# --------------------------------------------------------------- 11.3
print("\n[11.3] CacheConfig —— 断点续跑：write_cache / use_cache")
_, t_w, _ = ev(CASES10[:4], cache=CacheConfig(write_cache=True))
_cached, t_c, _ = ev(CASES10[:4], cache=CacheConfig(use_cache=True))
_, t_none, _ = ev(CASES10[:4], cache=CacheConfig(write_cache=False, use_cache=False))
_cached_scores = [tr.metrics_data[0].score for tr in _cached.test_results]
print(f"   首次 write_cache=True          : {t_w:.2f}s")
print(f"   二次 use_cache=True            : {t_c:.2f}s  分数={_cached_scores} ← 一次评委调用都没发")
print(f"   两个都关                       : {t_none:.2f}s")
print(f"   缓存文件：{PROJECT_ROOT / '.deepeval' / '.deepeval-cache.json'}")
print("   用法：跑批时 write_cache=True + use_cache=True，挂了重跑只补没跑过的")

# --------------------------------------------------------------- 11.4
print("\n[11.4] ErrorConfig —— 容错：ignore_errors / skip_on_missing_params")
bad = quiz_cases()
bad[6] = LLMTestCase(name="q07", input=f"{BOOM_MARK} 这条让评委抛异常", actual_output="无所谓")
try:
    ev(bad, error=ErrorConfig(ignore_errors=False))
except Exception as e:
    print(f"   ignore_errors=False → {type(e).__name__}: {e}   ← 整批中断，1 条坏数据毁 10 条")
_r, t_e, _ = ev(bad, error=ErrorConfig(ignore_errors=True))
_bad_tr = [tr for tr in _r.test_results if tr.metrics_data and tr.metrics_data[0].error]
print(f"   ignore_errors=True  → {len(_r.test_results)} 条全返回（{t_e:.2f}s），"
      f"坏的那条 error={_bad_tr[0].metrics_data[0].error!r} success={_bad_tr[0].success}")

# skip_on_missing_params：指标要 retrieval_context，但用例里没有
_miss = make_metric(params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                            SingleTurnParams.RETRIEVAL_CONTEXT])
try:
    ev(CASES10[:2], [_miss], error=ErrorConfig(ignore_errors=False, skip_on_missing_params=False))
except Exception as e:
    print(f"   缺 retrieval_context + skip=False → {type(e).__name__}: {str(e)[:64]}")
_skip, _, _ = ev(CASES10[:2], [_miss],
                 error=ErrorConfig(ignore_errors=False, skip_on_missing_params=True))
print(f"   缺 retrieval_context + skip=True  → metrics_data={_skip.test_results[0].metrics_data} "
      f"success={_skip.test_results[0].success}")
print("   坑：被跳过的用例 metrics_data 为空、success 却是 True —— 算通过率必须看 metrics_data")


# ######################################################################
# ######################################################################
# 实验 12：evaluate/types.py —— 10 条结果的逐条解剖 + 序列化 + 扁平化
# ######################################################################
# ######################################################################
print()
print("=" * 78)
print("实验 12：evaluate/types.py —— EvaluationResult / TestResult / MetricData（10 条）")
print("=" * 78)

_tr = result10.test_results[0]
_md = _tr.metrics_data[0]   
print("三兄弟验明正身：")
print(f"   整体     {type(result10).__name__:<18} EvaluationResult? {isinstance(result10, EvaluationResult)}")
print(f"   一条用例 {type(_tr).__name__:<18} TestResult?       {isinstance(_tr, TestResult)}")
print(f"   一个指标 {type(_md).__name__:<18} MetricData?      {isinstance(_md, MetricData)}")
print()
print("   EvaluationResult : " + ", ".join(EvaluationResult.model_fields))
print("   TestResult       : " + ", ".join(f.name for f in fields(TestResult)))
print("   MetricData       : " + ", ".join(MetricData.model_fields))

print()
print("10 条逐条看（index 就是输入顺序，name 来自 LLMTestCase(name=...)）：")
print("   idx | name   | success | score | threshold | error")
for _i, _tr2 in enumerate(result10.test_results):
    _m = _tr2.metrics_data[0]
    print(f"   {_i:>3} | {str(_tr2.name):<6} | {str(_tr2.success):<7} | "
          f"{str(_m.score):<5} | {str(_m.threshold):<9} | {_m.error}")
print(f"   通过率 = {sum(1 for t in result10.test_results if t.success)}/{len(result10.test_results)}")

print()
print("序列化：EvaluationResult 是 pydantic BaseModel")
_json_path = PROJECT_ROOT / "outputs" / "executor_demo" / "result10.json"
_json_path.parent.mkdir(parents=True, exist_ok=True)
_json_text = result10.model_dump_json(indent=2)
_json_path.write_text(_json_text, encoding="utf-8")
print(f"   model_dump_json() → {_json_path.name}（{len(_json_text)} 字符）前 8 行：")
for _line in _json_text.splitlines()[:8]:
    print(f"      {_line}")

print()
print("扁平化：报表要的就是这种一行一条（可直接 pd.DataFrame(rows)）")
_flat = []
for _tr3 in result10.test_results:
    for _m3 in _tr3.metrics_data or []:
        _flat.append({
            "case": _tr3.name,
            "metric": _m3.name,
            "score_01": _m3.score,
            "score_10": None if _m3.score is None else round(_m3.score * 10, 2),
            "threshold": _m3.threshold,
            "success": _m3.success,
            "error": _m3.error,
        })
_header = ("case", "metric", "score_01", "score_10", "threshold", "success", "error")
print("   " + " | ".join(_header))
for _row in _flat:
    print("   " + " | ".join(str(_row[k]) for k in _header))

print()
print("三种「结果」别搞混：")
print("   EvaluationResult        内存对象，进程退出就没了 → 当场加工/转报表行")
print("   test_run_*.json         results_folder 导出的整轮 TestRun → 归档、回溯")
print("   .deepeval/.latest_*.json 框架自动维护的最近一轮快照 → deepeval inspect 读它")


# ######################################################################
# 总览
# ######################################################################
print()
print("=" * 78)
print("总览：三个模块各管一段")
print("=" * 78)
print("""
deepeval.dataset   = 数据搬运工  Golden/TestCase 都往这装，但 evaluate() 只吃 list
                                 → 必须 convert + 拼成 list 再喂
deepeval.evaluate  = 调度员      AsyncConfig 控并发、DisplayConfig 控输出、
                                 CacheConfig 控断点续跑、ErrorConfig 控容错
evaluate/types.py  = 记账本      EvaluationResult → TestResult → MetricData
                                 → model_dump_json 落盘 / 拍平成 pandas 行
""")
print("Q1: 10 条数据全塞 add_golden，evaluate 能跑几条？为什么？")
print("Q2: throttle_value=0.6 跑 10 条，总耗时比基线多多少？为什么是线性涨？")
print("Q3: file_type='md' 但 print_results=False，会生成文件吗？")
print("Q4: use_cache=True 第二次跑，评委被调用几次？分数从哪来？")
print("Q5: skip_on_missing_params=True 跳过的用例，success 是什么值？有什么风险？")
