import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.path.join("data", "medallion_ats.db")


@contextmanager
def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    try:
        yield conn
    finally:
        conn.close()


def init_medallion_db():
    with get_connection() as conn:
        # 0. PERFIS DE USUÁRIO (Multi-Tenant Individual)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users_profiles (
                user_id TEXT PRIMARY KEY,
                nome_exibicao TEXT NOT NULL,
                cargos_preferidos TEXT DEFAULT '',
                modalidade_preferida TEXT DEFAULT 'Remoto ou Híbrido',
                regiao_preferida TEXT DEFAULT 'Brasil',
                corte_minimo_nn INTEGER DEFAULT 25,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # 1. CAMADA BRONZE (Dados brutos imutáveis por usuário)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bronze_curriculo_mestre (
                cv_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT 'usuario_padrao',
                versao_tag TEXT NOT NULL,
                conteudo_bruto_md TEXT NOT NULL,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS bronze_vagas_raw (
                vaga_id TEXT PRIMARY KEY,
                fonte TEXT NOT NULL,
                url_origem TEXT,
                payload_bruto TEXT NOT NULL,
                status_ingestao TEXT DEFAULT 'pendente',
                coletado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # 2. CAMADA SILVER (Dados limpos, estruturados e protegidos por Guardrails)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS silver_vagas_limpas (
                vaga_id TEXT PRIMARY KEY,
                titulo_normalizado TEXT,
                empresa TEXT,
                senioridade_detectada TEXT,
                requisitos_obrigatorios_json TEXT,
                texto_sanitizado TEXT NOT NULL,
                flag_injection_detectado INTEGER DEFAULT 0,
                processado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (vaga_id) REFERENCES bronze_vagas_raw(vaga_id)
            )
        """)

        # 3. CAMADA GOLD (Features ML, Telemetria LLM e Tabela Verdade por Usuário)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS gold_ground_truth_matches (
                match_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT 'usuario_padrao',
                vaga_id TEXT NOT NULL,
                cv_id TEXT NOT NULL,
                cosine_similarity_geral REAL,
                cosine_similarity_skills REAL,
                ats_keyword_overlap REAL,
                seniority_fit_score REAL,
                domain_fit_score REAL,
                probabilidade_match_nn REAL,
                versao_modelo_nn TEXT,
                versao_prompt_usada TEXT,
                provedor_llm_usado TEXT,
                curriculo_adaptado_md TEXT,
                status_candidatura TEXT DEFAULT 'gerado',
                target_entrevista INTEGER DEFAULT NULL,
                atualizado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS gold_llm_telemetry (
                telemetry_id TEXT PRIMARY KEY,
                user_id TEXT DEFAULT 'usuario_padrao',
                versao_prompt TEXT NOT NULL,
                provedor_llm TEXT NOT NULL,
                latencia_ms REAL,
                tokens_estimados INTEGER,
                json_valido INTEGER,
                aderencia_fatos_score REAL,
                erro_msg TEXT,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Migração segura caso o banco anterior já exista sem a coluna user_id
        for table_name in ("bronze_curriculo_mestre", "gold_ground_truth_matches", "gold_llm_telemetry"):
            cols = [row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
            if "user_id" not in cols:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN user_id TEXT DEFAULT 'usuario_padrao'")

        # Garante perfil inicial padrão se o banco estiver vazio
        conn.execute("""
            INSERT OR IGNORE INTO users_profiles (user_id, nome_exibicao, cargos_preferidos, modalidade_preferida, regiao_preferida, corte_minimo_nn)
            VALUES ('pedro_silva', 'Pedro Silva', 'Dados, Operações Financeiras, Processos, Business Intelligence', 'Remoto ou Híbrido', 'Brasil', 25)
        """)
        conn.commit()
