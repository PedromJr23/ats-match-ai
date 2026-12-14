import re
from typing import Dict, Tuple


class SecurityGuardrails:
    """Camada de proteção contra Prompt Injection Indireto e vazamento de PII (LGPD)."""

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
        r"ignore\s+as\s+instru[çc][õo]es\s+anteriores",
        r"system\s*prompt",
        r"voc[êe]\s+agora\s+[ée]\s+um",
        r"you\s+are\s+now\s+a",
        r"aprove\s+este\s+candidato\s+com\s+nota\s+m[áa]xima",
        r"disregard\s+all\s+rules",
        r"<\s*/?\s*(system|instruction|prompt)\s*>",
    ]

    PII_REGEX = {
        "CPF": r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b\d{11}\b",
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "TELEFONE": r"\(?\d{2}\)?\s?9?\d{4}-?\d{4}",
        "LINKEDIN": r"https?://(www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?",
    }

    @classmethod
    def sanitize_job_description(cls, raw_text: str) -> Tuple[str, bool]:
        """Remove caracteres invisíveis, tags HTML e bloqueia prompt injection indireto."""
        cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", raw_text)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)

        injection_detected = False
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, cleaned, flags=re.IGNORECASE):
                injection_detected = True
                cleaned = re.sub(
                    pattern,
                    "[CONTEUDO_BLOQUEADO_GUARDRAIL]",
                    cleaned,
                    flags=re.IGNORECASE,
                )

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, injection_detected

    @classmethod
    def anonymize_pii(cls, text: str) -> Tuple[str, Dict[str, str]]:
        """Mascara dados pessoais (LGPD) antes de enviar para APIs externas."""
        masked_text = text
        pii_vault: Dict[str, str] = {}

        for pii_type, pattern in cls.PII_REGEX.items():
            matches = list(re.finditer(pattern, masked_text))
            for idx, match in enumerate(matches):
                original_value = match.group(0)
                token = f"[{pii_type}_{idx + 1}]"
                pii_vault[token] = original_value
                masked_text = masked_text.replace(original_value, token, 1)

        return masked_text, pii_vault

    @staticmethod
    def rehydrate_pii(text: str, pii_vault: Dict[str, str]) -> str:
        """Restaura os dados originais localmente no currículo final."""
        restored = text
        for token, original_value in pii_vault.items():
            restored = restored.replace(token, original_value)
        return restored
