from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "judge_config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    _config: dict[str, Any] = yaml.safe_load(f)

_judge_cfg = _config["judge_model"]


class _JudgeHTTPClient:
    def __init__(self):
        self.api_key = str(_judge_cfg.get("api_key", "")).strip()
        self.base_url = str(_judge_cfg.get("base_url", "")).strip().rstrip("/")
        self.model = str(_judge_cfg.get("name", "")).strip()
        self.temperature = float(_judge_cfg.get("temperature", 0.0))
        assert self.api_key and self.base_url and self.model, (
            "judge_config.yaml 的 api_key/base_url/name 不能为空，"
            f"当前: name={self.model!r} base_url={self.base_url!r}"
        )

    def chat(self, user_prompt: str, max_tokens: int = 1500) -> str:
        import httpx
        from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=12),
            retry=retry_if_exception_type((httpx.HTTPError, TimeoutError)),
            reraise=True,
        )
        def _post():
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": self.temperature,
                "max_tokens": max_tokens,
            }

            # ====================================================================== #
            # ### 🎈🎈🎈 第 2 段：_JudgeHTTPClient.chat() 把 HTTP 返回 → 转成 raw 字符串
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            msg = data["choices"][0].get("message", {}) or {}

            # ❌ 只取 message["content"]，Reasoner 把评分写在 reasoning_content 时 = 空！
            content = msg.get("content") or ""
            # ===== Reasoner 兼容：DeepSeek-reasoner 经常把 6 行评分写在 reasoning_content 里，content 反而为空 =====
            if not isinstance(content, str) or not content.strip():
                reasoning = (
                    msg.get("reasoning_content")
                    or msg.get("thinking")
                    or msg.get("reasoning")
                    or ""
                )
                if isinstance(reasoning, str) and reasoning.strip():
                    content = reasoning
            # 统一剥掉 <think> 思考链标签（打分只看正文 6 行评分），兼容 content 和 reasoning_content 两种来源
            content = re.sub(r"<think[\s>][\s\S]*?</think>", "", content or "", flags=re.IGNORECASE)
            return content.strip() if isinstance(content, str) else str(content or "").strip()

        return _post()


_JUDGE_CLIENT: _JudgeHTTPClient | None = None


def _get_judge_client() -> _JudgeHTTPClient:
    global _JUDGE_CLIENT
    if _JUDGE_CLIENT is None:
        _JUDGE_CLIENT = _JudgeHTTPClient()
    return _JUDGE_CLIENT


class _JudgeModelCompat:
    def __init__(self):
        c = _get_judge_client()
        self.model = c.model
        self.base_url = c.base_url
        self.provider = str(_judge_cfg.get("provider", ""))

    def __repr__(self):
        return f"<Judge: {self.model} @ {self.base_url}>"


judge_model = _JudgeModelCompat()


INTERVIEW_JUDGE_PROMPT = """
你是一名AI与机器人领域的资深技术面试官，请严格按照以下4个维度给候选人的面试回答打分，满分10分。

【维度与分值范围】
1. 答题框架规范性   0-3分  （结构完整/层次清晰/符合题型标准模块 = 高分；零散无结构 = 低分）
2. 专业话术适配度   0-2分  （术语规范/面试专业口语化 = 高分；术语错/完全像论文 = 低分）
3. 题型范式匹配度   0-3分  （踩中该题型核心考点/答法对路 = 高分；思路错/重点偏 = 低分）
4. 答题策略有效性   0-2分  （核心得分点前置/主次分明 = 高分；通篇讲次要内容 = 低分）

【输出格式-必须严格按以下 6 行，不要任何额外内容】
总分：X/10
答题框架：X/3
专业话术：X/2
题型范式：X/3
答题策略：X/2
简要评语：（200字以内，扣分点+亮点）
""".strip()


class _SimpleTestCase:
    def __init__(self, question: str, answer: str, reference: str | None = None,
                 retrieval_context: list[str] | None = None):
        self.input = question
        self.actual_output = answer
        self.expected_output = reference
        self.retrieval_context = retrieval_context or []


# ====================================================================== #
# ### 🎈🎈🎈 第 3 段：_extract_score_from_text(raw) 正则抽 6 行，6行抽分打分器
# ### ✅ 指的是 s0_standard_metric.py 里的「要求评委必须按 6 行格式输出 + 正则从这 6 行里抽分数」的整套实现，包含两部分：
### 第一部分：强制评委输出的 6 行格式（Prompt 里写死，见 s0_standard_metric.py:94-100）
#我们给 DeepSeek-reasoner 当评委的 Prompt 结尾， 强制要求它只写这 6 行，不要任何额外内容 ：
#`【输出格式-必须严格按以下 6 行，不要任何额外内容】
#总分：X/10            ← 第 1 行：0~10 分，保留 1 位小数也可以
#答题框架：X/3        ← 第 2 行：维度 1，满分 3 分
#专业话术：X/2        ← 第 3 行：维度 2，满分 2 分
#题型范式：X/3        ← 第 4 行：维度 3，满分 3 分
#答题策略：X/2        ← 第 5 行：维度 4，满分 2 分
#简要评语：（200字以内，扣分点+亮点） ← 第 6 行：文字评语`

### 第二部分：从评委返回的字符串里用正则抽这 6 行（_extract_score_from_text，见 s0_standard_metric.py:113-149）6 行正则一一对应， 故意写成极简版，不做 fallback 游戏（你之前要求"不要过度设计"） ：

#要抽的行 正则表达式（`s0_standard_metric.py` 里的对应行） 
# 总分 X/10 `r"总分[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*10"` （L120） 
# 答题框架 X/3 `r"答题框架[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*3"` （L126） 
# 专业话术 X/2 `r"专业话术[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*2"` （L127） 
# 题型范式 X/3 `r"题型范式[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*3"` （L128） 
# 答题策略 X/2 `r"答题策略[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*2"` （L129） 
# 简要评语 xxx `r"简要评语[：:]\s*(.+)"` （L137）

### 3 条容错逻辑（仅此 3 条，多一条都没有）：
#1. 总分没抽到，但 4 个维度分都抽到了 → 4 维度加总当总分 （Reasoner 偶尔漏写"总分：X/10"但 4 行维度都写了）—— L142-143
#2. 所有正则都抓不到 → 判 0 分，reason 里塞原文前 300 字做诊断 （后面我们加了 reasoning_content 兜底后，这条基本不触发了）—— L149
#3. 第一次抽不到 0 分 → 再重试 1 次 （Prompt 开头加一句"你上次格式错了，重新按 6 行输出"）——`measure()` L179-194

def _extract_score_from_text(raw: str) -> tuple[float, dict[str, float], str]:
    """极简抽分：正则抓 6 行。抓不到返回 (0.0, {}, raw[:200] 诊断)"""
    total: float | None = None
    per_dim: dict[str, float] = {}
    reason: str = ""

    # ① 正则抓「总分：X/10」
    m = re.search(r"总分[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*10", raw)
    if m:
        total = float(m.group(1))

    # ② 正则抓 4 个维度分（答题框架X/3、专业话术X/2、题型范式X/3、答题策略X/2）
    dim_map = [
        ("framework",   r"答题框架[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*3"),
        ("terminology", r"专业话术[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*2"),
        ("paradigm",    r"题型范式[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*3"),
        ("strategy",    r"答题策略[：:]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*2"),
    ]
    for k, pat in dim_map:
        m2 = re.search(pat, raw)
        if m2:
            per_dim[k] = float(m2.group(1))

    # ③ 抓「简要评语：xxx」
    m3 = re.search(r"简要评语[：:]\s*(.+)", raw)
    if m3:
        reason = m3.group(1).strip()[:200]

    # 容错：total 没抽到，但 4 维度分齐了 → 维度加总当 total（Reasoner 偶尔漏写总分但维度全对）
    if total is None and len(per_dim) == 4:
        total = sum(per_dim.values())

    if total is not None:
        return max(0.0, min(float(total), 10.0)), per_dim, reason

    # 都没抓到：判 0，reason 里塞原文前 300 字做诊断
    return 0.0, {}, ("[格式不合规，判0分] 原文首段: " + raw.strip()[:300])




# （核心面试打分）HTTP 直连 DeepSeek 评委 + 6行正则抽分。这是 S0 评测的 主打分器 ，决定 6 分及格/不及格。
class InterviewStandardMetric:
    def __init__(self, threshold: float = 6.0):
        self.name = "s0_standard_score"
        self.criteria = "AI+机器人技术面试4维度满分10分 6分及格"
        self.threshold = threshold
        self.model = _get_judge_client().model
        self.per_dim_score: dict[str, float] = {}
        
        # 为什么`InterviewStandardMetric` 要有`score` /`success` /`reason` 这三个字段？
        # 因为（deepeval 规定的标准接口）
        self.score: float = 0.0
        self.success: bool = False
        self.reason: str = ""
        

    # ====================================================================== #
    # ### 🎈🎈🎈 第 1 段：调用评委，拿到 raw1/raw2（抽分输入本身）
    def measure(self, test_case) -> None:
        # 1. 拼打分 Prompt（把 INTERVIEW_JUDGE_PROMPT + 题目 + 回答 + 参考要求拼起来）
        question = getattr(test_case, "input", "")
        answer = getattr(test_case, "actual_output", "")
        reference = getattr(test_case, "expected_output", None)
        prompt = (
            f"{INTERVIEW_JUDGE_PROMPT}\n\n"
            f"【面试题目】\n{question}\n\n"
            f"【候选人回答】\n{answer}\n\n"
        )
        if reference:
            prompt += f"【答题要求（参考）】\n{reference}\n\n"
        prompt += "请严格按 6 行格式输出评分结果："

        # ────────────────────────────────────────── 
        # # 🔴 【抽分输入从这里来】：第一次调用评委 → 拿到 raw1（字符串） 
        # # 也就是你问的「打分器抽分输入」 
        # # raw1 的来源：_get_judge_client().chat() → 内部走 HTTP 调 DeepSeek 
        # # ────────────────────────────────────────── 
        raw1 = _get_judge_client().chat(prompt, max_tokens= 1500 ) 
        # 直接把 raw1 喂给 _extract_score_from_text() 做正则抽分 
        total, per_dim, reason = _extract_score_from_text(raw1)

        # 第一次格式不合规（total=0.0 且 per_dim 一个都没抓到）→ 重试 1 次
        if total == 0.0 and not per_dim:
            retry_prompt = (
                f"你上一次的输出没有按要求的 6 行格式输出，我读不到分数。\n"
                f"请你严格重新打分，必须包含这 6 行：总分/答题框架/专业话术/题型范式/答题策略/简要评语，\n"
                f"不要任何额外解释。\n\n"
                f"【面试题目】\n{question}\n\n"
                f"【候选人回答】\n{answer}\n"
            )
            raw2 = _get_judge_client().chat(retry_prompt, max_tokens=1500)
            total, per_dim, reason = _extract_score_from_text(raw2)
            # # 还抽不到 → 就用 raw1[:150] + raw2[:150] 拼成 interview_reason
            # 如果重试抓到分，reason 就用评委写的；还是抓不到，就用 raw2 原文首段做诊断
            if total == 0.0 and not per_dim:
                reason = (
                    f"[两次格式都不合规，判0分] 第一次：{raw1.strip()[:150]} | 第二次：{raw2.strip()[:150]}"
                )

        self.score = max(0.0, min(float(total), 10.0))
        self.per_dim_score = per_dim
        self.reason = reason or raw1.strip()[:1500]
        self.success = self.score >= self.threshold


def build_interview_metric(threshold: float = 6.0):
    return InterviewStandardMetric(threshold=threshold)


def build_test_case(
    *,
    question: str,
    answer: str,
    reference: str | None = None,
    retrieval_context: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
):
    return _SimpleTestCase(question, answer, reference, retrieval_context)


__all__ = [
    "INTERVIEW_JUDGE_PROMPT",
    "build_interview_metric",
    "build_test_case",
    "judge_model",
]
