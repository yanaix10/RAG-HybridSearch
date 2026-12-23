"""Unified LLM client supporting Gemini API, OpenAI-compatible / LLM Gateway proxy, and local Ollama."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx
from google import genai
from google.genai import types

from rag_hybrid.config import Settings, get_settings


@dataclass
class LLMOutput:
    """Text response and metadata from an LLM completion call."""

    text: str
    provider: str


class LLMClient:
    """Generates grounded responses via Gemini API or local Ollama."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._gemini_client: genai.Client | None = None

    def _get_gemini_client(self) -> genai.Client:
        api_key = self.settings.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        if self._gemini_client is None:
            self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _generate_gemini(self, system_prompt: str, user_prompt: str, max_retries: int = 3) -> LLMOutput:
        client = self._get_gemini_client()
        candidates = [self.settings.gemini_model]
        for backup in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
            if backup not in candidates:
                candidates.append(backup)

        last_err: Exception | None = None
        for model_name in candidates:
            for attempt in range(max_retries):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=self.settings.llm_temperature,
                            max_output_tokens=self.settings.llm_max_output_tokens,
                        ),
                    )
                    text = (resp.text or "").strip()
                    if not text:
                        raise RuntimeError(f"Gemini ({model_name}) returned an empty response.")
                    return LLMOutput(text=text, provider=f"gemini:{model_name}")
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    if "requestsperday" in msg.replace(" ", "") or "perday" in msg:
                        break
                    if any(tok in msg for tok in ("429", "503", "504", "resource_exhausted", "unavailable", "rate", "quota")):
                        time.sleep(min(2.0 * (2**attempt), 10.0))
                        continue
                    raise
        raise RuntimeError(f"Gemini failed across candidate models {candidates}: {last_err}")

    def _generate_ollama(self, system_prompt: str, user_prompt: str) -> LLMOutput:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_predict": self.settings.llm_max_output_tokens,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        if not text:
            raise RuntimeError("Ollama returned an empty response.")
        return LLMOutput(text=text, provider=f"ollama:{self.settings.ollama_model}")

    def _generate_openai_compatible(self, system_prompt: str, user_prompt: str) -> LLMOutput:
        """Call an OpenAI-compatible Chat Completions endpoint (e.g. LLM Gateway or OpenAI)."""
        base_url = self.settings.openai_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        api_key = self.settings.openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self.settings.openai_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_output_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        text = str(message.get("content", "")).strip()
        if not text:
            raise RuntimeError("OpenAI-compatible endpoint returned an empty response.")
        return LLMOutput(text=text, provider=f"openai_compatible:{self.settings.openai_model}")

    def generate(self, system_prompt: str, user_prompt: str) -> LLMOutput:
        """Call configured LLM provider (Gemini, OpenAI-compatible / LLM Gateway, or Ollama)."""
        if self.settings.llm_provider == "openai_compatible":
            return self._generate_openai_compatible(system_prompt, user_prompt)
        if self.settings.llm_provider == "ollama":
            return self._generate_ollama(system_prompt, user_prompt)

        api_key = self.settings.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        if api_key:
            return self._generate_gemini(system_prompt, user_prompt)

        return self._generate_ollama(system_prompt, user_prompt)
