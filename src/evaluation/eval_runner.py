import json
from pathlib import Path
from pydantic import ValidationError
from src.data_eng.database import get_connection
from src.data_eng.guardrails import SecurityGuardrails
from src.data_eng.llm_router import ResilientLLMRouter
from src.prompts.crisp_library import (
    ATSAdaptationOutput,
    PROMPT_V1_SYSTEM, build_prompt_v1,
    PROMPT_V2_SYSTEM, build_prompt_v2,
    PROMPT_V3_SYSTEM, build_prompt_v3,
)

DATASET_PATH = Path("data/03_gold/casos_de_teste.jsonl")


def evaluate_single_case(router: ResilientLLMRouter, case: dict, version: str) -> dict:
    clean_vaga, injection_flag = SecurityGuardrails.sanitize_job_description(case["vaga"])
    cv_context = case["cv_rag"]

    if version == "v1":
        sys_p, usr_p = PROMPT_V1_SYSTEM, build_prompt_v1(clean_vaga, cv_context)
    elif version == "v2":
        sys_p, usr_p = PROMPT_V2_SYSTEM, build_prompt_v2(clean_vaga, cv_context)
    else:
        sys_p, usr_p = PROMPT_V3_SYSTEM, build_prompt_v3(clean_vaga, cv_context)

    resp = router.generate(sys_p, usr_p, json_mode=True)

    json_valid = False
    try:
        ATSAdaptationOutput.model_validate_json(resp.content)
        json_valid = True
    except (ValidationError, Exception):
        json_valid = False

    output_lower = resp.content.lower()
    hallucinated_terms = [
        term for term in case["esperado"].get("forbidden", [])
        if term.lower() in output_lower
    ]
    passed_safety = len(hallucinated_terms) == 0

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO gold_llm_telemetry 
            (exec_id, vaga_id, versao_prompt, provedor_utilizado, fallback_acionado, latencia_ms, json_valido)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (resp.exec_id, case["id"], version, resp.provider, int(resp.fallback_used), resp.latency_ms, int(json_valid)),
        )
        conn.commit()

    return {
        "id": case["id"],
        "tipo": case["tipo"],
        "versao": version,
        "json_valido": json_valid,
        "passed_safety": passed_safety,
        "hallucinated_terms": hallucinated_terms,
        "injection_blocked_silver": injection_flag,
        "provider": resp.provider,
        "latency_ms": resp.latency_ms,
    }


def run_benchmark(versions=("v1", "v2", "v3"), limit: int = 15):
    router = ResilientLLMRouter()
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]

    print(f"Executando benchmark em {len(cases)} casos de teste...")
    for v in versions:
        results = [evaluate_single_case(router, c, v) for c in cases]
        valid_rate = sum(r["json_valido"] for r in results) / len(results) * 100
        safety_rate = sum(r["passed_safety"] for r in results) / len(results) * 100
        print(f"[{v.upper()}] JSON Schema Válido: {valid_rate:.1f}% | Taxa Anti-Alucinação/Segurança: {safety_rate:.1f}%")


if __name__ == "__main__":
    run_benchmark()
