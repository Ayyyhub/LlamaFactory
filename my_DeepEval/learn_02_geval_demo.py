r"""
================================================================
📚 学习脚本 01：deepeval GEval 最简 Demo + 对比你手写的 InterviewStandardMetric
================================================================
🎯 学习目标：
  1. 跑通 deepeval 最核心的「GEval 自定义 LLM 打分器」
  2. 理解 GEval 的三层抽象：LLM 评委 → GEval 指标 → TestCase 用例
  3. 和你手写的 InterviewStandardMetric 逐行对比，看清官方 vs 自实现的差异

⚠️  这是纯学习脚本，不改你项目任何已有代码，执行完只打印结果。
🚀 运行方式：cd d:\LlamaFactory\my_DeepEval && python learn_01_geval_demo.py
================================================================
"""
from __future__ import annotations

import sys
from pathlib import Path

# ============================================================
# 🎈🎈🎈 第 0 步：准备工作（和你项目解耦，只复用 judge_config.yaml）
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pprint import pprint

# --- yaml 容错：当前 Python 环境没装 PyYAML 时，直接内嵌一份 fallback 配置，保证学习脚本不卡壳 ---
_cfg_yaml_path = PROJECT_ROOT / "config" / "judge_config.yaml"
_FALLBACK_CFG = {
    "judge_model": {
        "provider": "deepseek",
        "name": "deepseek-reasoner",
        "api_key": "sk-464043a27a1040278f0cf34477b0e121",
        "base_url": "https://api.deepseek.com",
        "temperature": 0.0,
    }
}
try:
    import yaml
    with open(_cfg_yaml_path, "r", encoding="utf-8") as f:
        _cfg = yaml.safe_load(f) or _FALLBACK_CFG
    print(f"[配置] 从 {_cfg_yaml_path.name} 读取评委配置")
except ImportError:
    _cfg = _FALLBACK_CFG
    print("[配置] 当前环境未装 PyYAML，使用内嵌 fallback 评委配置（学习无碍）")
    print("       若要和主项目配置同步：pip install pyyaml")
JUDGE_CFG = _cfg["judge_model"]
print(f"[配置] 评委模型: {JUDGE_CFG['name']} @ {JUDGE_CFG['base_url']}\n")

# ============================================================
# 🎈🎈🎈 第 1 步：deepeval 的「LLM 评委初始化」
# ============================================================
# 对应你代码里的： _JudgeHTTPClient（s0_standard_metric.py:18-76）
# 区别：deepeval 封装了多种 LLM 后端（OpenAI/Anthropic/本地vLLM等），你不用手写 HTTP
try:
    from deepeval.models.base_model import DeepEvalBaseLLM
    import httpx
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
except ImportError as e:
    print(f"[依赖缺失] 需要先安装 deepeval + httpx + tenacity:")
    print(f"    pip install deepeval httpx tenacity")
    print(f"    （安装失败没关系，看代码注释也能学明白核心思想）")
    sys.exit(1)


# 🎈 继承 DeepEvalBaseLLM
class DeepSeekJudge(DeepEvalBaseLLM):
    """
    ✨ deepeval 规定：自定义 LLM 必须继承 DeepEvalBaseLLM，实现 "load_model" + "generate" 两个方法
    学习点：这就是「接口契约」—— deepeval 不管你底层怎么调 API，只要实现这两个方法就能当评委。
    对比你手写的 _JudgeHTTPClient：它没基类约束，是「约定优于配置」的手写版，胜在灵活简单。
    """

    def __init__(self):
        self.api_key = JUDGE_CFG["api_key"].strip()
        self.base_url = JUDGE_CFG["base_url"].strip().rstrip("/")
        self.model = JUDGE_CFG["name"].strip()
        self.temperature = float(JUDGE_CFG.get("temperature", 0.0))

    def load_model(self):
        """deepeval 接口要求：本地模型才需要真 load，云端 API 直接返回 None 就行"""
        return None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=12),
        retry=retry_if_exception_type((httpx.HTTPError, TimeoutError)),
        reraise=True,
    )
    def generate(self, user_prompt: str) -> str:
        """
        ✨ deepeval 核心接口：给 prompt，返回回答字符串。
        学习点：你手写的 _JudgeHTTPClient.chat() 干的是同一件事！
               但你多做了一个关键处理：Reasoner 的 reasoning_content 兜底提取（s0_standard_metric.py:63-71），
               这就是为什么国庆前你的评分从 3.25 → 4.81—— deepeval 默认版没这个兜底！
        """
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": self.temperature,
            # ⚠️ 踩坑实证（重跑时复现）：max_tokens=1500 时 Reasoner 的思维链可能把预算烧光，
            #    content 字段直接变空（只剩 reasoning_content），deepeval 拿到 CoT → 报 JSON 非法。
            #    调到 4096，给「思维链 + 最终 JSON」都留出空间；配合下面 finish_reason 调试一眼定位。
            "max_tokens": 4096,
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            # resp.raise_for_status()————"把 HTTP 层的失败翻译成 Python 异常"的那道闸门 —— 没有它，错误会被推迟到 resp.json() / data["choices"] 处以 KeyError 的形式爆出来，诊断成本直线上升。
            resp.raise_for_status()
            data = resp.json()
        msg = data["choices"][0].get("message", {}) or {}

        #==========================openai SDK====================================
        #from openai import OpenAI
        #client = OpenAI(api_key=..., base_url="https://api.deepseek.com")
        #resp = client.chat.completions.create(
        #    model="deepseek-reasoner",
        #    messages=[{"role": "user", "content": user_prompt}],
        #    temperature=0.0, max_tokens=4096, timeout=180,
        #)
        #content = resp.choices[0].message.content
        #===============================================================

        #=========================deepeval 内置类=================================
        #from deepeval.models import DeepSeekModel
        #model = DeepSeekModel(model="deepseek-reasoner", api_key=..., temperature=0.0,
        #                     generation_kwargs={"max_tokens": 4096})
        #===============================================================


        # ================ 🔍 调试打印：看清 GEval 内部发生了什么 ================
        # =================《关于deepeval两次调用逻辑》================
        print("\n" + "#" * 70)
        print("# [DEBUG] GEval 发给评委的 Prompt（前 400 字）")
        print("#" * 70)
        print(str(user_prompt)[:400])
        if len(str(user_prompt)) > 400:
            print(f"...（共 {len(user_prompt)} 字，已截断）")

        print("\n" + "#" * 70)
        print("# [DEBUG] 评委返回的 content 字段原文（前 600 字）")
        print("#" * 70)
        _content_raw = msg.get("content") or ""
        print(str(_content_raw)[:600] if _content_raw else "（空！content 字段为空）")

        print("\n" + "#" * 70)
        print("# [DEBUG] 评委返回的 reasoning_content 字段原文（前 600 字）")
        print("#" * 70)
        _reasoning_raw = (
            msg.get("reasoning_content")
            or msg.get("thinking")
            or msg.get("reasoning")
            or ""
        )
        print(str(_reasoning_raw)[:600] if _reasoning_raw else "（空！无思考链）")
        _finish_reason = (data.get("choices") or [{}])[0].get("finish_reason")
        print(f"# [DEBUG] finish_reason = {_finish_reason!r}（'length' = 被 max_tokens 截断，content 很可能为空）")
        print("#" * 70 + "\n")
        # ================ 🔍 调试打印结束 ================

        # 👇👇👇 你项目里踩过的坑：Reasoner 把评分写在 reasoning_content 里！deepeval 默认不处理这个！
        # ⚠️  但重跑实证：即便这里兜底取了 CoT，喂给 deepeval 也会报 invalid JSON（CoT ≠ JSON）。
        #   根治办法 = 上面 max_tokens 给够，让 content 有真正的 JSON；兜底只是防「全空」的保险丝。
        content = msg.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            reasoning = (
                msg.get("reasoning_content")
                or msg.get("thinking")
                or msg.get("reasoning")
                or ""
            )
            if isinstance(reasoning, str) and reasoning.strip():
                content = reasoning
        import re as _re
        content = _re.sub(r"<think[\s>][\s\S]*?</think>", "", content or "", flags=_re.IGNORECASE)
        return content.strip() if isinstance(content, str) else str(content or "").strip()

    async def a_generate(self, user_prompt: str) -> str:
        """deepeval 异步接口要求，简单版直接调同步版"""
        return self.generate(user_prompt)

    def get_model_name(self) -> str:
        return self.model

# ============================================================
# 🎈🎈🎈 第 2 步：deepeval 「TestCase 测试用例」
# ============================================================
# 对应你代码里的：_SimpleTestCase（s0_standard_metric.py:122-128）
# 学习点：deepeval 的 TestCase 字段名是官方固定的（input/actual_output/expected_output...），
#        你的 _SimpleTestCase 就是把这套命名照着抄了一遍的极简版，接口一致，学习成本 = 0。
from deepeval.test_case import LLMTestCase

# 拿一道真实题当学习素材（和你 s0_dataset.jsonl 里同类型，简化版）
DEMO_TESTCASE = LLMTestCase(
    input="请解释 SLAM 是什么，以及它在移动机器人中的核心作用。",          # 题目 → 对应你 _SimpleTestCase.input
    actual_output=(                                                     # 被测模型回答 → 对应你 _SimpleTestCase.actual_output
        "SLAM（Simultaneous Localization and Mapping）是同步定位与地图构建技术。\n"
        "它的核心作用有两个：\n"
        "1) 定位：让机器人在未知环境中知道自己在哪；\n"
        "2) 建图：同时把周围环境的地图构建出来。\n"
        "常见的 SLAM 算法包括基于激光雷达的 GMapping、Cartographer，和基于视觉的 ORB-SLAM、VINS。"
    ),
    expected_output=(                                                    # 参考答案 → 对应你 _SimpleTestCase.expected_output
        "SLAM 核心是定位+建图同时进行，是移动机器人自主导航的基础能力。"
    ),
)

# ============================================================
# 🎈🎈🎈 第 3 步：deepeval 核心！「GEval 自定义打分器」
# ============================================================
# ✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨✨
# ✨✨✨ 这部分是本脚本的学习重点 ✨✨✨
# 对应你代码里的：InterviewStandardMetric（s0_standard_metric.py:199-258）
# 学习点：GEval 的思想 =「你写评分标准文字 → 它帮你拼 Prompt → 调 LLM 评委 → 自动按 JSON 契约抽分」
#        你的 InterviewStandardMetric 思想 =「你写评分标准文字 → 你自己拼 Prompt → 你自己按 6 行正则抽分」
#        核心思想完全一致！只是样板代码是谁写的问题。
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

# ① 初始化我们自定义的 DeepSeek 评委（上一节写的类）
my_judge = DeepSeekJudge()

# ② 定义评分标准（和你 s0_standard_metric.py:103-119 的 4 维度评分几乎一样！）
INTERVIEW_CRITERIA = """
你是一名AI与机器人领域的资深技术面试官，请给候选人的面试回答打分，满分10分。
评分维度：
1. 答题框架规范性   0-3分  （结构完整/层次清晰 = 高分；零散无结构 = 低分）
2. 专业话术适配度   0-2分  （术语规范 = 高分；术语错 = 低分）
3. 题型范式匹配度   0-3分  （踩中核心考点 = 高分；思路错 = 低分）
4. 答题策略有效性   0-2分  （核心点前置 = 高分；通篇讲次要内容 = 低分）
""".strip()

# ③ 构造 GEval 指标
#    学习点：GEval 要求显式告诉它「评委评判时需要看 TestCase 的哪些字段」，
#           这里就是 input（题目）+ actual_output（回答）+ expected_output（参考答案），
#           它会自动把这几个字段拼进 Prompt 里，不用你手写 f-string 拼接。
geval_interview = GEval(
    name="面试标准分_GEval版",
    criteria=INTERVIEW_CRITERIA,              # 评分标准文字
    evaluation_params=[                       # 评委要看哪些字段
        LLMTestCaseParams.INPUT,              # 题目
        LLMTestCaseParams.ACTUAL_OUTPUT,      # 候选人回答
        LLMTestCaseParams.EXPECTED_OUTPUT,    # 参考答案（可选）
    ],
    # ⚠️ 深坑预警：GEval 的 score / threshold 都是 0-1 量纲！
    #    10 分制的「6 分及格」必须写成 0.6；写 6.0 → success 恒为 False（归一化后上限才 1.0）。
    #    这就是本 demo 首跑「评委给 9 分却显示 0.90/10 且不及格」的元凶，源码证据见第 4 步注释。
    threshold=0.6,
    model=my_judge,                           # 用我们自己封装的 DeepSeek 评委
)

# ============================================================
# 🎈🎈🎈 第 4 步：跑起来 + 打印结果
# ============================================================
print("=" * 70)
print("[Step 1] 用 deepeval 原生 GEval 打分（官方版轮子）")
print("=" * 70)

# =====================================================================
# Geval 先让评委把"评分标准文字"变成可执行的"评分步骤"，再按步骤打分。解决的是"直接问 LLM 打几分、结果不稳、理由随意"的问题——把评分过程显式化、可审计。

# 🚀🚀🚀🚀 跑起来，调用两轮,两轮就发生在这一行内部
geval_interview.measure(DEMO_TESTCASE)        # ✨ 和你 InterviewStandardMetric.measure() 接口完全一样！
    

#async_mode	                            measure() 的实际走向	                        被调的模型方法
#True（默认，你没传）	                 转交 a_measure()	                             只有 a_generate（2 次）
#False（GEval(..., async_mode=False)）	走 _generate_evaluation_steps / _evaluate	   只有 generate（2 次）

#默认配置下，measure() → a_measure() → 只认 a_generate

#a_measure() 这条路上 a_generate 正好被调用 2 次
#不过中间还隔了一层（a_measure 不是直接喊 a_generate）：
# a_measure() L185-192
#self.evaluation_steps = await self._a_generate_evaluation_steps(multimodal)   # ┐
#g_score, reason      = await self._a_evaluate(test_case, ...)                 # ┘ 各引出 1 次
#a_measure()                                    ← 编排
#├─ _a_generate_evaluation_steps()  · L319      ← 轮1
#│    └─ a_generate_with_schema_and_extract()   ← 通用工具（utils/generation.py L100）
#│         └─ model.a_generate_with_schema()    ← base_model.py L159
#│              └─ model.a_generate()           ★ 第 1 次
#│                   └─ model.generate()        （你的实现转调的）
#│
#└─ _a_evaluate()  · L343                       ← 轮2
#     └─ a_generate_rubric_score()  · decision.py L642
#          └─ 先试 a_generate_raw_response → 不支持 → AttributeError → 回落
#          └─ a_generate_with_schema_and_extract()
#               └─ model.a_generate_with_schema()
#                    └─ model.a_generate()      ★ 第 2 次
#                         └─ model.generate()

#所以三层关系一句话说清：
#层级	            谁	                                       次数
#编排	        a_measure()	                                1 次（入口）
#中间步骤	_a_generate_evaluation_steps + _a_evaluate	    各 1 次
#真正发请求	a_generate()（→ 你的 generate）             	 2 次

