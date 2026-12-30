"""A small client for LLMs that accept OpenAI-style chat requests with tools.

Gemini, Groq and Ollama all do, so switching provider is one line in .env.
"""
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .db import DEFAULT_DIR

# name: (address, key variable, default model, seconds between requests)
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
               "gemini-3.5-flash-lite", 4.5),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b", 6.5),
    "ollama": ("http://localhost:11434/v1", None, "qwen3:8b", 0),
}


class LLMError(Exception):
    """The request failed and trying again now will not help."""


class QuotaExhausted(LLMError):
    """The free limit is used up, or the service stayed overloaded."""


@dataclass
class LLM:
    provider: str
    url: str
    model: str
    key: str = field(default="", repr=False)
    min_seconds: float = 0
    max_retries: int = 4
    max_wait: float = 65
    _last_call: float = field(default=0, repr=False)

    def complete(self, messages: list, tools: list) -> tuple[dict, dict]:
        """Returns the assistant message and token usage."""
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto"}
        for attempt in range(self.max_retries + 1):
            wait = self._last_call + self.min_seconds - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                data = self._post(body)
                message = data["choices"][0]["message"]
                # Send every other field back unchanged: Gemini rejects the next
                # request if its "thought_signature" is missing.
                message.pop("reasoning", None)
                usage = data.get("usage") or {}
                return message, {"input": usage.get("prompt_tokens", 0),
                                 "output": usage.get("total_tokens", 0) - usage.get("prompt_tokens", 0)}
            except urllib.error.HTTPError as error:
                detail = self._clean(error.read().decode("utf-8", "replace"))
                if error.code in (401, 403):
                    raise LLMError(f"{self.provider} rejected the API key. Check .env. {detail}") from None
                if error.code == 404:
                    raise LLMError(f"Model {self.model!r} was not found on {self.provider}. {detail}") from None
                bad_tool_call = error.code == 400 and "tool call" in detail.lower()
                if error.code != 429 and error.code < 500 and not bad_tool_call:
                    raise LLMError(f"{self.provider} error {error.code}: {detail}") from None
                delay = self._delay(error, attempt)
                if attempt == self.max_retries or delay > self.max_wait:
                    kind = LLMError if bad_tool_call else QuotaExhausted
                    raise kind(f"{self.provider} error {error.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == self.max_retries:
                    raise LLMError(f"Could not reach {self.provider}: {self._clean(str(error))}") from None
                delay = 2 ** attempt
            except (KeyError, IndexError, json.JSONDecodeError):
                if attempt == self.max_retries:
                    raise LLMError(f"{self.provider} sent a reply without a message.") from None
                delay = 2 ** attempt
            time.sleep(delay)

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self.url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": "churn-agent/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    @staticmethod
    def _delay(error, attempt) -> float:
        try:
            return float(error.headers.get("Retry-After"))
        except (TypeError, ValueError):
            return (15 if error.code == 429 else 3) * 2 ** min(attempt, 2)

    def _clean(self, text: str) -> str:
        text = text.replace(self.key, "[key]") if self.key else text
        return " ".join(text.split())[:400]


def from_env() -> list[LLM]:
    """The chosen provider first, then any other provider that has a key as a backup."""
    load_dotenv(DEFAULT_DIR.parent / ".env")
    chosen = (os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    if chosen not in PROVIDERS:
        raise LLMError(f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}")
    found = []
    for name in [chosen] + [p for p in PROVIDERS if p not in (chosen, "ollama")]:
        url, key_name, model, pause = PROVIDERS[name]
        key = (os.environ.get(key_name) or "").strip() if key_name else ""
        if key_name and not key:
            continue
        if name == chosen:
            model = (os.environ.get("LLM_MODEL") or "").strip() or model
        found.append(LLM(name, url, model, key, pause))
    return found
