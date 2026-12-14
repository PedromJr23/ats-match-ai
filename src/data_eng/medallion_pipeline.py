import hashlib
from src.data_eng.database import get_connection
from src.data_eng.guardrails import SecurityGuardrails


class MedallionPipeline:
    """Gerencia o ciclo de vida Bronze -> Silver -> Gold com idempotência."""

    @staticmethod
    def generate_vaga_id(url: str, raw_text: str) -> str:
        base = url.strip().lower() if url else raw_text[:200].strip().lower()
        return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]

    def ingest_to_bronze(self, raw_text: str, fonte: str = "manual", url: str = "") -> str:
        vaga_id = self.generate_vaga_id(url, raw_text)
        with get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO bronze_vagas_raw (vaga_id, fonte, url_origem, payload_bruto)
                VALUES (?, ?, ?, ?)
                """,
                (vaga_id, fonte, url, raw_text),
            )
            conn.commit()
        return vaga_id

    def process_bronze_to_silver(self, vaga_id: str, titulo: str, empresa: str = "") -> bool:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT payload_bruto FROM bronze_vagas_raw WHERE vaga_id = ?",
                (vaga_id,),
            ).fetchone()

            if not row:
                return False

            sanitized_text, injection_flag = SecurityGuardrails.sanitize_job_description(
                row["payload_bruto"]
            )

            conn.execute(
                """
                INSERT OR REPLACE INTO silver_vagas_limpas 
                (vaga_id, titulo_normalizado, empresa, texto_sanitizado, flag_injection_detectado)
                VALUES (?, ?, ?, ?, ?)
                """,
                (vaga_id, titulo.strip(), empresa.strip(), sanitized_text, int(injection_flag)),
            )
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(bronze_vagas_raw)").fetchall()]
            if "status_ingestao" not in cols:
                conn.execute("ALTER TABLE bronze_vagas_raw ADD COLUMN status_ingestao TEXT DEFAULT 'pendente'")

            conn.execute(
                "UPDATE bronze_vagas_raw SET status_ingestao = 'processado' WHERE vaga_id = ?",
                (vaga_id,),
            )
            conn.commit()
        return True
