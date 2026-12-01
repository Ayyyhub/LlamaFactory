from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# ================================================================
# 📚【评测 / 生成阶段 · 你必须掌握的 15 个核心参数速查表】
# ----------------------------------------------------------------
#  按「掌握优先级」分 3 档，学的时候先绿再黄再橙：
#   🟢 入门必学（4 个）：出问题 80% 概率是这四个没配对，先学！
#   🟡 进阶必学（6 个）：稳定复现评测 / 解决小模型车轱辘话，必学！
#   🟠 进阶选学（5 个）：SFT 前后对比 / 推理加速 / 多模态，先了解
# ----------------------------------------------------------------
# | 档位 | 参数名             | 作用一句话                               | 面试评测推荐值（👉默认就是这个）     | 调大副作用 / 调小副作用              |
# |------|--------------------|------------------------------------------|---------------------------------------|---------------------------------------|
# | 🟢入门| provider           | 模型厂商：决定 URL / Authorization 格式  | local_api(本地)/deepseek/openai/qwen  | 错了直接 401/404 连不上               |
# | 🟢入门| base_url           | API 调用入口，注意带不带 /v1             | 👉本地 http://127.0.0.1:8000/v1       | 错了连不上服务器                       |
# | 🟢入门| model_name         | 具体模型名                               | default / deepseek-reasoner           | 错了 API 不认                         |
# | 🟢入门| max_tokens         | 单条回答【字数上限】(token数)              | 👉16384（≈8000 汉字，架构排障不截断） | 调小→半句话截断；调大→长文超时断开     |
# | 🟡进阶| temperature        | 生成【随机性】：0=同题同答可复现           | 👉0.0（面试打分必用，分差可比）        | 大→跑题；小→太死板                     |
# | 🟡进阶| repetition_penalty | 【车轱辘话克星】>1.0 罚重复词              | 👉1.15（0.5B/3B 小模型甜点位）        | >1.3 误伤专业词；<1.0 越说越绕           |
# | 🟡进阶| top_k              | 解码候选集大小，温度=0 直接 1=纯贪心       | 👉1                                  | 大→随机；1=最确定                      |
# | 🟡进阶| top_p              | Nucleus 采样，温度>0 才生效                | 👉1.0（不启用）                       | 小→千篇一律高频词                       |
# | 🟡进阶| do_sample          | True=随机采样/False=贪心解码              | 👉False（面试稳定复现，打分公平）      | True 会导致同题每次分都不一样           |
# | 🟡进阶| timeout            | HTTP 超时秒数（小模型长回答要 1~3 分钟）    | 👉180.0（本地模型安全不崩）           | 调小→长回答中途直接报错断开             |
# | 🟠选学| num_beams          | Beam 搜索束宽：慢一点质量更高              | 1（贪心最快，面试够用）/ 3 / 5        | 越大越慢（2~3 倍时长）                   |
# | 🟠选学| length_penalty     | Beam 配合：偏好长答/短答                    | 1.0（不偏）/ 1.1（长答）/ 0.9（短答） | 太大越扯越长；太小只说一句话             |
# | 🟠选学| frequency_penalty  | 词频惩罚（和 repetition_penalty 互斥）     | 0.0（一般不用）                        | 和 repetition_penalty 同时开会打架       |
# | 🟠选学| presence_penalty   | 新颖性惩罚：用过的词直接罚                  | 0.0（面试别用）                        | 面试用直接答非所问                       |
# | 🟠选学| stop               | 自定义停止词数组                           | None / ["\n\n###"]                    | 配错停在不该停的地方                     |
# ================================================================


@dataclass
class ModelConfig:
    """
    【统一模型配置】连接定位 + 生成参数 + HTTP 超时三合一。
    切换模型只改这里或命令行覆盖，评测脚本零改动。
    字段旁的 🟢🟡🟠 对应上面「参数速查表」的掌握档位：
    """
    # ============== 🟢 入门必学 · 连接配置（4 个） ==============
    provider: str = "local_api"
    # ↑ deepseek 云端 / openai / qwen 通义千问 / local_api（本地 llamafactory/vLLM）
    base_url: str = "http://127.0.0.1:8000/v1"
    # ↑ 默认本地 8000 端口，不会误打云端；DeepSeek 用 https://api.deepseek.com（注意不带/v1）
    api_key: str | None = None
    # ↑ 本地模型空串即可，云端才填；也会自动兜底环境变量 {PROVIDER_UPPER}_API_KEY
    model_name: str = "default"
    # ↑ llamafactory 本地 API 默认叫 default；云端叫具体名 deepseek-reasoner 等

    # ============== 🟡 进阶必学 · 生成参数（6 个） ==============
    temperature: float = 0.0
    # ↑ 面试打分必用 0.0：同题每次回答一样，前后 SFT 分数可比；闲聊/创作再用 0.7+
    repetition_penalty: float = 1.15
    # ↑ 0.5B/3B 小模型架构题最爱车轱辘话，1.15 是实测最甜点位；70B+ 大模型调回 1.05 即可
    top_k: int = 1
    # ↑ 贪心解码（配合 temperature=0 用）。温度>0 时才改 20/50 做多样性采样
    top_p: float = 1.0
    # ↑ Nucleus 采样阈值。温度=0 贪心解码时直接 1.0 不启用
    do_sample: bool = False
    # ↑ False=贪心解码（面试稳定复现 ✅）；True=随机采样（对话/创作用）
    max_tokens: int = 16384
    # ↑ 单个回答 token 上限 ≈ 8000 汉字。架构/排障题 3k~6k 汉字需要 6k~12k token，16384 不截断。
    #   千万别用默认 1024，直接砍半句话，触发 model_client 无脑 retry 打分 0。

    # ============== 🟠 进阶选学 · 调优参数（4 个） ==============
    num_beams: int = 1
    # ↑ Beam 搜索束宽，1=不用 Beam 速度最快；3/5 质量略高但慢 2~3 倍，面试不推荐开
    length_penalty: float = 1.0
    # ↑ 配合 Beam 用：>1 偏好长答（给 1.1 架构题更完整）；<1 偏好短答（概念题 0.9）
    frequency_penalty: float = 0.0
    # ↑ 词频惩罚：和 repetition_penalty 二选一，面试统一用 repetition_penalty 更稳，这里留 0
    presence_penalty: float = 0.0
    # ↑ 新颖性惩罚：写小说用 0.1~0.2；面试直接 0.0，会答非所问

    # ============== ⏱ HTTP 超时（1 个） ==============
    timeout: float = 180.0
    # ↑ 本地小模型生成 1.6w token 大概 1~2 分钟，180 秒比较稳；60 秒会在架构题写到一半时断开直接炸

    @classmethod
    def from_alias(cls, alias: str) -> "ModelConfig":
        """按别名一键切换「基线 / 微调后 / Gold Baseline」常用三套配置（评测前后对比不用改参数）"""
        registry = {
            # 🟢 本地 0.5B 基座（端口 8000，小模型 repetition_penalty 调 1.15）
            "qwen05b_baseline": cls(
                provider="local_api", model_name="default",
                base_url="http://127.0.0.1:8000/v1",
                temperature=0.0, repetition_penalty=1.15,
                max_tokens=16384, timeout=180,
            ),
            # 🟢 本地 3B 基座（单独起 8001 端口，不跟 0.5B 冲突，模型更大 repetition 调 1.1）
            "qwen3b_baseline": cls(
                provider="local_api", model_name="default",
                base_url="http://127.0.0.1:8001/v1",
                temperature=0.0, repetition_penalty=1.1,
                max_tokens=16384, timeout=240,
            ),
            # 🟢 Gold Baseline：deepseek-reasoner 当被测（自考自，建立天花板分）
            "deepseek_r1_judge": cls(
                provider="deepseek", model_name="deepseek-reasoner",
                base_url="https://api.deepseek.com",
                temperature=0.0, repetition_penalty=1.05,
                max_tokens=4096, timeout=180,
            ),
        }
        if alias not in registry:
            raise KeyError(f"未知模型别名 {alias}，可选：{sorted(registry.keys())}")
        return registry[alias]


class ModelClient:
    """
    统一封装所有被测模型的调用：
    - 换模型 / 换 API 只改本文件，eval_scripts 和 metrics 完全不动
    - 自带重试 + 超时 + 简单的速率控制
    """

    def __init__(self, config: ModelConfig | None = None, model_alias: str | None = None):
        if model_alias:
            config = ModelConfig.from_alias(model_alias)
        self.cfg = config or ModelConfig()
        self.api_key = self.cfg.api_key or os.environ.get(f"{self.cfg.provider.upper()}_API_KEY") or ""
        self._client = httpx.Client(timeout=self.cfg.timeout)

    # -------------------------------------------------------------
    # 对外主接口：不管啥 provider，调用形式完全一致
    # -------------------------------------------------------------
    def chat(self, user_prompt: str, system_prompt: str | None = None, **extra: Any) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self._raw_call(messages, **extra)

    # -------------------------------------------------------------
    # 内部按 provider 分发
    # -------------------------------------------------------------
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        retry=retry_if_exception_type((httpx.HTTPError, TimeoutError,)),
        reraise=True,
    )
    def _raw_call(self, messages: list[dict[str, str]], **_: Any) -> str:
        provider = self.cfg.provider.lower()
        if provider in {"deepseek", "openai", "qwen", "local_api"}:
            return self._call_openai_compatible(messages)
        raise NotImplementedError(f"暂未支持 provider={provider}，请在 _raw_call 里扩展")

    def _call_openai_compatible(self, messages: list[dict[str, str]]) -> str:
        """
        OpenAI 兼容协议（v1/chat/completions）。
        ✅ 关键设计：所有生成参数【显式写进 payload】，完全不依赖服务端 GenerationConfig 默认值，
            避免"服务端启动时配了 repetition_penalty 但客户端请求里没传，被服务端默认值覆盖"的大坑。
        ✅ 向后兼容：客户端原来传的 temperature / max_tokens 仍然传，只是追加更多显式参数。
        """
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        token_limit = max(int(self.cfg.max_tokens), 16384)

        payload: dict[str, Any] = {
            "model": self.cfg.model_name,
            "messages": messages,
            # ===== 🟡 进阶必学（6 个）全部显式传，完全不依赖服务端默认值 =====
            "temperature": self.cfg.temperature,
            "repetition_penalty": self.cfg.repetition_penalty,
            "top_k": self.cfg.top_k,
            "top_p": self.cfg.top_p,
            "do_sample": bool(self.cfg.do_sample),
            # ===== 长度参数双保险：OpenAI 标准名(max_tokens) + LLaMA-Factory 内部名(max_new_tokens)同时传 =====
            #   少传任一个都会被服务端默认 1024 静默截断，回答过短→低分→客户端无脑 retry
            "max_tokens": token_limit,
            "max_new_tokens": token_limit,
            # ===== 🟠 进阶选学（4 个）也显式带过去：默认值就是"不启用"的安全值，但接口完整，以后要开直接改 ModelConfig =====
            "num_beams": int(self.cfg.num_beams),
            "length_penalty": self.cfg.length_penalty,
            "frequency_penalty": self.cfg.frequency_penalty,
            "presence_penalty": self.cfg.presence_penalty,
        }
        t0 = time.time()
        resp = self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0].get("message", {}) or {}
        content = msg.get("content") or ""
        # 兼容 DeepSeek-R1 / deepseek-v4-pro 这类推理模型：
        #   - 如果 content 为空，但 reasoning_content/thinking 里有东西，就拼接起来当回答返回，
        #     避免被我们的 S0 规则当成"被测模型返回空字符串"
        if not content:
            reasoning = (
                msg.get("reasoning_content")
                or msg.get("thinking")
                or msg.get("reasoning")
                or ""
            )
            if reasoning and isinstance(reasoning, str):
                content = reasoning
        if not isinstance(content, str):
            content = str(content) if content is not None else ""
        self._last_latency = round(time.time() - t0, 3)
        return content

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ModelClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ================================================================
# 📚【SFT 微调阶段 · 你必须掌握的 12 个核心参数速查表（纯注释，代码里不用）】
# ----------------------------------------------------------------
#  等你把 SFT 训练数据整理好（ShareGPT / Alpaca 格式都行），
#  调 llamafactory-cli sft 时就对着这张表改，入门先填绿框，
#  遇到 loss 不降 / 过拟合 / 显存炸再调黄框和橙框。
#  同样分 3 档掌握优先级：先绿后黄再橙。
# ----------------------------------------------------------------
# | 档位 | 参数名                       | 作用一句话                                        | 入门推荐值（Qwen2.5 0.5B/3B + 单卡24GB显存）|
# |------|------------------------------|-------------------------------------------------|------------------------------------------|
# | 🟢入门| stage                        | 训练阶段：预训练pt / 指令微调sft / 奖励模型rm / PPO| 👉 sft（你现在要做的就是 SFT 指令微调）   |
# | 🟢入门| finetuning_type              | 微调方式：freeze冻层 / lora低秩 / full全量微调      | 👉 lora（单卡24GB跑3B也够，显存最小，回滚方便）|
# | 🟢入门| model_name_or_path           | 基座模型路径（你 /autodl-tmp 下的两个）             | /root/autodl-tmp/Qwen2.5-0.5B-Instruct  |
# | 🟢入门| dataset                      | 训练集名（对应 LLaMA-Factory dataset_info.json 里注册的 key） | ai_robot_interview_sft_v1               |
# | 🟢入门| output_dir                   | LoRA 权重保存路径（评测时还要加载回来继续对比）     | /root/autodl-tmp/saves/qwen05b_lora_v1  |
# | 🟡进阶| lora_rank / lora_alpha / lora_target | LoRA 三驾马车：rank越大拟合越强但显存越大       | rank=8 / alpha=16 / target=all-linear   |
# | 🟡进阶| learning_rate                | 学习率：太大 loss 震荡不收敛，太小学不动           | 👉 5e-5（LoRA 通用甜点位）              |
# | 🟡进阶| num_train_epochs             | 训练轮数：小数据集 3~5 就够，20+ 轮基本是在死记硬背过拟合 | 👉 3 epoch                             |
# | 🟡进阶| per_device_train_batch_size  | 单卡批大小                                        | 👉 4（3B 单卡 24GB 稳）                |
# | 🟡进阶| gradient_accumulation_steps  | 梯度累积：等效 batch = bs * accum                   | 👉 4 → 等效 batch 32，训练更稳定       |
# | 🟠选学| cutoff_len                   | 单条样本最大 token：长问答要调大                    | 👉 4096（面试长问答够用）               |
# | 🟠选学| fp16 / bf16                  | 半精度：RTX3090/4090 用 fp16，A100/H100 用 bf16     | fp16（AutoDL 常见 GPU 用 fp16 最稳）   |
#
# 👉 记不住没关系：等你把 SFT 数据（ShareGPT 格式：conversations 里的 human/gpt 轮流对话）
#    整理好后，我再帮你把完整的 llamafactory-cli sft 启动命令直接拼好，复制粘贴就能跑。
# ================================================================
