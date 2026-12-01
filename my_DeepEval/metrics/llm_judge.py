from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

# ================================================================
# P1/P2 共用评委客户端（只读 config/judge_config.yaml，不改任何现有模块）
# - reasoning_content 兜底：DeepSeek-reasoner 常把内容写在 reasoning_content
# - 剥掉 <think> 标签：打分只看正文
# - 只对传输层错误重试，格式问题交给调用方处理
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "judge_config.yaml"


def load_judge_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("judge_model", {}) or {}


def judge_chat(
    user_prompt: str,
    max_tokens: int = 1200,
    temperature: float | None = None,
) -> str:
    import httpx
    from tenacity import (
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )

    cfg = load_judge_config()
    api_key = str(cfg.get("api_key", "")).strip()
    base_url = str(cfg.get("base_url", "")).strip().rstrip("/")
    model = str(cfg.get("name", "")).strip()
    temp = float(cfg.get("temperature", 0.0)) if temperature is None else temperature
    if not (api_key and base_url and model):
        raise RuntimeError("judge_config.yaml 的 api_key / base_url / name 不能为空")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=12),
        retry=retry_if_exception_type((httpx.HTTPError, TimeoutError)),
        reraise=True,
    )
    def _post() -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temp,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
        content = msg.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            for key in ("reasoning_content", "thinking", "reasoning"):
                alt = msg.get(key)
                if isinstance(alt, str) and alt.strip():
                    content = alt
                    break
        content = re.sub(r"<think[\s>][\s\S]*?</think>", "", content or "", flags=re.IGNORECASE)
        return content.strip() if isinstance(content, str) else ""

    return _post()


__all__ = ["judge_chat", "load_judge_config", "CONFIG_PATH"]
