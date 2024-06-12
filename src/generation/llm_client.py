"""
LLM client supporting OpenAI ChatCompletion and OpenAI-compatible local endpoints.

Implements exponential-backoff retry, token usage tracking, and a thin
abstraction so the rest of the codebase does not depend on the OpenAI SDK
directly. Pass base_url and a local model name to use Ollama, vLLM, or any
server that speaks the OpenAI chat API.
"""

import logging
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str


@dataclass
class TokenUsage:
    """Cumulative token usage across all calls in a session."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    num_calls: int = 0

    def add(self, response: LLMResponse) -> None:
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.total_tokens += response.total_tokens
        self.num_calls += 1


class LLMClient:
    """
    Thin wrapper around the OpenAI client with retry logic.

    Args:
        model: Model name, e.g. "gpt-4-turbo-preview" or "mistral:7b-instruct".
        temperature: Sampling temperature (0.0 for deterministic).
        max_tokens: Maximum tokens in the completion.
        base_url: Override for local/self-hosted endpoints.
        api_key: Override for API authentication.
        max_retries: Number of retry attempts on transient errors.
        retry_base_delay: Initial retry wait in seconds (doubles each attempt).
        retry_max_delay: Maximum retry wait in seconds.
    """

    def __init__(
        self,
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 30.0,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self.usage = TokenUsage()

        kwargs: Dict = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url

        self._client = OpenAI(**kwargs)

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Call the chat completion endpoint with retry.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            temperature: Override instance temperature for this call.
            max_tokens: Override instance max_tokens for this call.

        Returns:
            LLMResponse with content and token counts.
        """
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=max_tok,
                )
                result = LLMResponse(
                    content=response.choices[0].message.content or "",
                    model=response.model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    finish_reason=response.choices[0].finish_reason or "stop",
                )
                self.usage.add(result)
                return result

            except Exception as exc:
                last_exc = exc
                delay = min(self.retry_base_delay * (2 ** attempt), self.retry_max_delay)
                logger.warning(
                    "LLM call attempt %d/%d failed: %s. Retrying in %.1fs",
                    attempt + 1, self.max_retries, exc, delay,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(delay)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts"
        ) from last_exc

    def complete(self, prompt: str, system: str = "") -> str:
        """Convenience wrapper: return only the content string."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages).content

    def count_tokens(self, text: str) -> int:
        """Approximate token count using tiktoken."""
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(self.model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
