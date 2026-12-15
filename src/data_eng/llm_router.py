import os
import time
import uuid
import requests
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from src.data_eng.guardrails import SecurityGuardrails

load_dotenv()


def _get_secret(key_name: str) -> str:
    val = os.getenv(key_name) or ""
    if not val:
        try:
            import streamlit as st
            if key_name in st.secrets:
                val = str(st.secrets[key_name])
        except Exception:
            pass
    return val.strip().strip("'\"")


@dataclass
class LLMResponse:
    content: str
    provider: str
    fallback_used: bool
    latency_ms: float
    exec_id: str


class ResilientLLMRouter:
    """
    Roteador Multi-Camada Resiliente:
    - Camada 1: Ollama Local (Privacidade total / Custo R$ 0)
    - Camada 2: Google Gemini (gemini-2.5-flash -> gemini-2.5-flash-lite) com máscara PII (LGPD)
    - Camada 3: Contingência Cloud OpenAI-Compatible (Groq Llama-3.3-70B ou Grok/xAI) com máscara PII
    """

    def __init__(
        self,
        ollama_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
        gemini_model: str = "gemini-3.5-flash-lite",
        ollama_timeout: int = 10,
    ):
        self.ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.gemini_model = gemini_model
        self.ollama_timeout = ollama_timeout

        self.gemini_api_key = _get_secret("GEMINI_API_KEY")
        raw_groq = _get_secret("GROQ_API_KEY")
        raw_xai = _get_secret("XAI_API_KEY")
        if raw_groq.startswith(("xai-", "grok_")) and not raw_xai:
            self.xai_api_key = raw_groq
            self.groq_api_key = ""
        else:
            self.groq_api_key = raw_groq
            self.xai_api_key = raw_xai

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
            raise RuntimeError("GEMINI_API_KEY não configurada.")

        from google import genai
        from google.genai import types

        if self.gemini_api_key.startswith("AQ."):
            client = genai.Client(vertexai=True, api_key=self.gemini_api_key)
        else:
            client = genai.Client(api_key=self.gemini_api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
            response_mime_type="application/json" if json_mode else "text/plain",
        )

        candidate_models = list(dict.fromkeys([
            self.gemini_model,
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
        ]))

        last_exc = None
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=config,
                )
                self.gemini_model = model_name
                return response.text
            except Exception as exc:
                last_exc = exc
                print(f"[GEMINI FALLBACK] Falha em {model_name} ({exc}).")
                time.sleep(1.0)

        raise RuntimeError(f"Gemini indisponível: {last_exc}")

    def _call_openai_compatible(
        self,
        endpoint_url: str,
        api_key: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            if "json" not in system_prompt.lower() and "json" not in user_prompt.lower():
                payload["messages"][0]["content"] += "\nResponda estritamente em formato JSON válido."

        resp = requests.post(endpoint_url, headers=headers, json=payload, timeout=45)
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
        force_provider: Optional[str] = None,
    ) -> LLMResponse:
        exec_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        # CAMADA 1: Ollama Local
        if force_provider not in ("gemini", "groq", "grok"):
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
                print(f"[CAMADA 1 -> 2] Ollama indisponível ({exc}). Acionando nuvem com máscara LGPD...")

        # Anonimização PII (LGPD) antes de qualquer envio externo
        safe_user_prompt, pii_vault = SecurityGuardrails.anonymize_pii(user_prompt)
        errors = []

        # CAMADA 2: Google Gemini
        if self.gemini_api_key and force_provider not in ("groq", "grok"):
            try:
                raw_cloud = self._call_gemini(system_prompt, safe_user_prompt, json_mode)
                restored = SecurityGuardrails.rehydrate_pii(raw_cloud, pii_vault)
                latency = (time.perf_counter() - start_time) * 1000
                return LLMResponse(
                    content=restored,
                    provider=f"google/{self.gemini_model}",
                    fallback_used=True,
                    latency_ms=round(latency, 2),
                    exec_id=exec_id,
                )
            except Exception as exc:
                errors.append(f"Gemini: {exc}")
                print(f"[CAMADA 2 -> 3] Gemini falhou ({exc}). Acionando provedor reserva...")

        # CAMADA 3A: Groq (Llama 3.3 70B - Free Tier Ultra Rápido)
        if self.groq_api_key and force_provider != "grok":
            try:
                groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
                raw_cloud = self._call_openai_compatible(
                    "https://api.groq.com/openai/v1/chat/completions",
                    self.groq_api_key,
                    groq_model,
                    system_prompt,
                    safe_user_prompt,
                    json_mode,
                )
                restored = SecurityGuardrails.rehydrate_pii(raw_cloud, pii_vault)
                latency = (time.perf_counter() - start_time) * 1000
                return LLMResponse(
                    content=restored,
                    provider=f"groq/{groq_model}",
                    fallback_used=True,
                    latency_ms=round(latency, 2),
                    exec_id=exec_id,
                )
            except Exception as exc:
                errors.append(f"Groq: {exc}")

        # CAMADA 3B: Grok / xAI
        if self.xai_api_key:
            try:
                grok_model = os.getenv("XAI_MODEL", "grok-3-mini")
                raw_cloud = self._call_openai_compatible(
                    "https://api.x.ai/v1/chat/completions",
                    self.xai_api_key,
                    grok_model,
                    system_prompt,
                    safe_user_prompt,
                    json_mode,
                )
                restored = SecurityGuardrails.rehydrate_pii(raw_cloud, pii_vault)
                latency = (time.perf_counter() - start_time) * 1000
                return LLMResponse(
                    content=restored,
                    provider=f"xai/{grok_model}",
                    fallback_used=True,
                    latency_ms=round(latency, 2),
                    exec_id=exec_id,
                )
            except Exception as exc:
                errors.append(f"Grok/xAI: {exc}")

        if not errors:
            raise RuntimeError("Nenhuma chave API encontrada (GEMINI_API_KEY ou GROQ_API_KEY) no .env ou st.secrets.")
        diag = (
            f"[Chaves detectadas -> GEMINI: {'OK (' + self.gemini_api_key[:6] + '...)' if self.gemini_api_key else 'VAZIA'}, "
            f"GROQ: {'OK (' + self.groq_api_key[:6] + '...)' if self.groq_api_key else 'VAZIA'}] "
        )
        raise RuntimeError(diag + " | ".join(errors))
