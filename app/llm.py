"""LiteLLM wrapper — unified interface for any provider.

Usage:
    from app.llm import chat_completion
    reply = await chat_completion(messages=[{"role": "user", "content": "hi"}])
"""

from __future__ import annotations
import litellm
from typing import Any
from app.config import config

# Silence LiteLLM's verbose logs in production
litellm.set_verbose = config.debug


async def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    timeout: int | None = None,
    **kwargs: Any,
) -> Any:
    """Send a chat completion request via LiteLLM.

    Returns the raw response object. Access choices via response.choices[0].
    """
    resp = await litellm.acompletion(
        model=model or config.llm.model,
        api_key=config.llm.api_key,
        api_base=config.llm.base_url,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
        tool_choice=tool_choice,
        timeout=timeout or config.llm.timeout,
        num_retries=config.llm.max_retries,
        **kwargs,
    )
    return resp


async def chat_simple(
    prompt: str,
    *,
    system: str = "",
    model: str | None = None,
    temperature: float = 0.7,
) -> str:
    """Simplified wrapper: prompt in, text out."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = await chat_completion(messages, model=model, temperature=temperature)
    return resp.choices[0].message.content or ""
