import os
import time
import uuid
import requests
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from src.data_eng.guardrails import SecurityGuardrails

load_dotenv()


@dataclass
class LLMResponse:
    content: str
    provider: str
    fallback_used: bool
    latency_ms: float
    exec_id: str


class ResilientLLMRouter:
    """
    Roteador Resiliente:
    1. Tenta Ollama local (Llama 3.1 / Qwen 2.5 - Custo R$ 0 e privacidade total).
    2. Em falha/timeout, mascara PII (LGPD) e aciona Google Gemini API (Free Tier).
    """

    def __init__(
        self,
        ollama_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
        gemini_model: str = "gemini-3.5-flash-lite",
        ollama_timeout: int = 45,
    ):
        self.ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.gemini_model = gemini_model
        self.ollama_timeout = ollama_timeout
        self.gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip("'\"")

    def _call_ollama(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        payload = {
            "model": self.ollama_model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if json_mode:
            payload["format"] = "json"

        response = requests.post(self.ollama_url, json=payload, timeout=self.ollama_timeout)
        response.raise_for_status()
        return response.json()["response"]

    def _call_gemini(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY nÃ£o configurada no arquivo .env")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=user_prompt,
            config=config,
        )
        return response.text

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
        force_provider: Optional[str] = None,
    ) -> LLMResponse:
        exec_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        if force_provider != "gemini":
            try:
                raw_output = self._call_ollama(system_prompt, user_prompt, json_mode)
                latency = (time.perf_counter() - start_time) * 1000
                return LLMResponse(
                    content=raw_output,
                    provider=f"ollama/{self.ollama_model}",
                    fallback_used=False,
                    latency_ms=round(latency, 2),
                    exec_id=exec_id,
                )
            except Exception as exc:
                print(f"[FALLBACK] Ollama indisponÃ­vel ({exc}). Roteando para Gemini com mÃ¡scara LGPD...")

        safe_user_prompt, pii_vault = SecurityGuardrails.anonymize_pii(user_prompt)
        raw_cloud_output = self._call_gemini(system_prompt, safe_user_prompt, json_mode)
        restored_output = SecurityGuardrails.rehydrate_pii(raw_cloud_output, pii_vault)

        latency = (time.perf_counter() - start_time) * 1000
        return LLMResponse(
            content=restored_output,
            provider=f"google/{self.gemini_model}",
            fallback_used=True,
            latency_ms=round(latency, 2),
            exec_id=exec_id,
        )
