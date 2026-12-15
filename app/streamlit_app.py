import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import re
import json
import uuid
import streamlit as st
from pypdf import PdfReader
from docx import Document

from src.data_eng.database import init_medallion_db, get_connection
from src.data_eng.medallion_pipeline import MedallionPipeline
from src.data_eng.llm_router import ResilientLLMRouter
from src.rag.vector_store import ResumeRAGStore
from src.prompts.crisp_library import PROMPT_V3_SYSTEM, build_prompt_v3
from src.ml_model.neural_matcher import FeatureExtractor, NeuralMatchPredictor
from src.agents.job_scraper_agent import JobSearchAgent

st.set_page_config(page_title="ATS Match AI — Plataforma Multi-Usuário", layout="wide")
init_medallion_db()


def slugify_user(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return clean or f"user_{str(uuid.uuid4())[:6]}"


def extract_text_from_upload(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        parts = []
        for section in doc.sections:
            for p in section.header.paragraphs:
                if p.text.strip():
                    parts.append(p.text.strip())
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_vals:
                    parts.append(" | ".join(dict.fromkeys(row_vals)))
        return "\n".join(parts).strip()
    else:
        return raw_bytes.decode("utf-8", errors="ignore").strip()


def build_docx_from_markdown(md_text: str) -> bytes:
    doc = Document()
    for line in md_text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if clean.startswith("# "):
            doc.add_heading(clean[2:].strip(), level=1)
        elif clean.startswith("## "):
            doc.add_heading(clean[3:].strip(), level=2)
        elif clean.startswith("### "):
            doc.add_heading(clean[4:].strip(), level=3)
        elif clean.startswith("- ") or clean.startswith("* "):
            doc.add_paragraph(clean[2:].replace("**", ""), style="List Bullet")
        else:
            doc.add_paragraph(clean.replace("**", ""))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


st.title("🎯 ATS Match AI — Engenharia Generativa & Busca Individualizada")
st.caption("Multi-Usuário • Arquitetura Medalhão (Bronze/Silver/Gold) • RAG • Prompts CRISP • Rede Neural Sigmóide")

with st.sidebar:
    st.header("👤 0. Perfil do Candidato")
    with get_connection() as conn:
        all_users = conn.execute("SELECT * FROM users_profiles ORDER BY criado_em ASC").fetchall()

    user_map = {u["nome_exibicao"]: dict(u) for u in all_users}
    selected_user_name = st.selectbox("Selecione seu perfil:", list(user_map.keys()))
    active_user = user_map[selected_user_name]
    user_id = active_user["user_id"]

    with st.expander("➕ Criar Novo Candidato / Usuário"):
        novo_nome = st.text_input("Nome completo do novo usuário:", placeholder="Ex: Mariana Costa")
        if st.button("Criar Perfil Individual"):
            if novo_nome.strip():
                new_uid = slugify_user(novo_nome)
                with get_connection() as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO users_profiles
                        (user_id, nome_exibicao, cargos_preferidos, modalidade_preferida, regiao_preferida, corte_minimo_nn)
                        VALUES (?, ?, '', 'Remoto ou Híbrido', 'Brasil', 25)
                        """,
                        (new_uid, novo_nome.strip()),
                    )
                    conn.commit()
                st.success(f"Perfil '{novo_nome}' criado! Selecione-o acima.")
                st.rerun()

    st.divider()
    st.header("📄 1. Currículo Base Individual (RAG)")
    cv_id_user = f"cv_{user_id}"

    # Carrega o CV salvo no banco para este usuário se ainda não estiver na sessão desse usuário
    session_cv_key = f"cv_text_{user_id}"
    if session_cv_key not in st.session_state:
        with get_connection() as conn:
            saved_cv = conn.execute(
                "SELECT conteudo_bruto_md FROM bronze_curriculo_mestre WHERE cv_id = ?",
                (cv_id_user,),
            ).fetchone()
        if saved_cv:
            st.session_state[session_cv_key] = saved_cv["conteudo_bruto_md"]
        else:
            st.session_state[session_cv_key] = (
                f"{active_user['nome_exibicao']}\n"
                "Resumo Profissional, Experiências, Tecnologias e Formação..."
            )

    uploaded_cv = st.file_uploader(
        f"Upload CV de {active_user['nome_exibicao']} (.pdf, .docx, .txt):",
        type=["pdf", "docx", "txt", "md"],
        key=f"uploader_{user_id}",
    )

    if uploaded_cv is not None:
        upload_sig = f"{uploaded_cv.name}_{uploaded_cv.size}"
        if st.session_state.get(f"last_up_{user_id}") != upload_sig:
            extracted = extract_text_from_upload(uploaded_cv)
            if extracted:
                st.session_state[session_cv_key] = extracted
                st.session_state[f"last_up_{user_id}"] = upload_sig
                with get_connection() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO bronze_curriculo_mestre (cv_id, user_id, versao_tag, conteudo_bruto_md) VALUES (?, ?, ?, ?)",
                        (cv_id_user, user_id, "v1.0", extracted),
                    )
                    conn.commit()
                st.success(f"CV de {active_user['nome_exibicao']} salvo ({len(extracted)} chars)!")

    cv_mestre = st.text_area(
        "Currículo Base Ativo:",
        height=240,
        key=session_cv_key,
    )

    if st.button("💾 Salvar Meu Currículo na Camada Bronze"):
        with get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO bronze_curriculo_mestre (cv_id, user_id, versao_tag, conteudo_bruto_md) VALUES (?, ?, ?, ?)",
                (cv_id_user, user_id, "v1.0", cv_mestre),
            )
            conn.commit()
        st.success(f"Currículo de {active_user['nome_exibicao']} salvo com isolamento!")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Gerar CV Adaptado (Individual)",
    "2️⃣ Meu Agente de Busca Personalizado",
    "3️⃣ Meu CRM & Tabela Verdade",
    "4️⃣ Telemetria & Guardrails (R4/R5)",
])

with tab1:
    st.info(f"Candidato ativo: **{active_user['nome_exibicao']}** (`{user_id}`)")
    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("📌 Vaga Alvo")
        titulo_default = st.session_state.get(f"sel_title_{user_id}", "")
        empresa_default = st.session_state.get(f"sel_comp_{user_id}", "")
        url_default = st.session_state.get(f"sel_url_{user_id}", "")
        desc_default = st.session_state.get(f"sel_desc_{user_id}", "")

        titulo_vaga = st.text_input("Título da Vaga", value=titulo_default, key=f"t_vaga_{user_id}")
        empresa_vaga = st.text_input("Empresa", value=empresa_default, key=f"e_vaga_{user_id}")
        url_vaga = st.text_input("URL da Vaga (opcional)", value=url_default, key=f"u_vaga_{user_id}")
        texto_vaga = st.text_area("Descrição completa da vaga:", value=desc_default, height=230, key=f"d_vaga_{user_id}")

        if st.button("🚀 Gerar Meu Currículo Adaptado", type="primary", key=f"btn_gen_{user_id}"):
            pipeline = MedallionPipeline()
            agent = JobSearchAgent()

            if url_vaga.strip() and not texto_vaga.strip():
                with st.spinner("Extraindo vaga da URL..."):
                    try:
                        texto_vaga = agent.fetch_from_url(url_vaga.strip())
                    except Exception as url_err:
                        st.error(f"Não foi possível extrair a vaga pela URL ({url_err}). Cole o texto no campo 'Descrição completa da vaga'.")
                        st.stop()

            if not texto_vaga.strip():
                st.error("Informe a URL ou cole a descrição da vaga.")
            elif len(cv_mestre.strip()) < 40:
                st.error("Envie ou preencha seu Currículo Base na barra lateral antes de gerar.")
            else:
                vaga_id = pipeline.ingest_to_bronze(texto_vaga, fonte="manual", url=url_vaga)
                pipeline.process_bronze_to_silver(vaga_id, titulo_vaga or "Vaga Alvo", empresa_vaga or "Empresa")

                with get_connection() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO bronze_curriculo_mestre (cv_id, user_id, versao_tag, conteudo_bruto_md) VALUES (?, ?, ?, ?)",
                        (cv_id_user, user_id, "v1.0", cv_mestre),
                    )
                    silver_row = conn.execute(
                        "SELECT texto_sanitizado, flag_injection_detectado FROM silver_vagas_limpas WHERE vaga_id = ?",
                        (vaga_id,),
                    ).fetchone()

                if silver_row["flag_injection_detectado"]:
                    st.warning("⚠️ Guardrail R5: Tentativa de Prompt Injection neutralizada na camada Silver!")

                features = FeatureExtractor.extract_features(silver_row["texto_sanitizado"], cv_mestre)
                nn = NeuralMatchPredictor()
                nn_res = nn.predict_with_gradients(features)

                rag = ResumeRAGStore(use_embeddings=False)
                rag.index_resume(cv_mestre)
                top_chunks = "\n".join(rag.retrieve(silver_row["texto_sanitizado"], top_k=6))

                router = ResilientLLMRouter()
                with st.spinner(f"Adaptando currículo de {active_user['nome_exibicao']} via CRISP v3..."):
                    try:
                        llm_resp = router.generate(
                            PROMPT_V3_SYSTEM,
                            build_prompt_v3(silver_row["texto_sanitizado"], top_chunks, cv_mestre),
                            json_mode=True,
                        )
                    except Exception as llm_err:
                        st.error(f"Erro real dos provedores LLM: {llm_err}")
                        st.stop()

                with get_connection() as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO gold_ground_truth_matches
                        (match_id, user_id, vaga_id, cv_id, cosine_similarity_geral, cosine_similarity_skills,
                         ats_keyword_overlap, seniority_fit_score, domain_fit_score,
                         probabilidade_match_nn, versao_modelo_nn, versao_prompt_usada,
                         provedor_llm_usado, curriculo_adaptado_md)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4())[:12], user_id, vaga_id, cv_id_user,
                            float(features[0]), float(features[1]), float(features[2]),
                            float(features[3]), float(features[4]),
                            nn_res["probabilidade_match"], "mlp_sigmoid_v2", "crisp_v3",
                            llm_resp.provider, llm_resp.content,
                        ),
                    )
                    conn.commit()

                st.session_state[f"last_res_{user_id}"] = {
                    "nn": nn_res,
                    "llm": llm_resp,
                }

    with col2:
        if f"last_res_{user_id}" in st.session_state:
            res = st.session_state[f"last_res_{user_id}"]
            st.subheader("📊 Predição TensorFlow (Camada Sigmóide)")
            m1, m2 = st.columns(2)
            m1.metric("Probabilidade de Match P(y=1)", f"{res['nn']['probabilidade_match']*100:.1f}%")
            m2.metric("Derivada Local σ'(z)", f"{res['nn']['derivada_sigmoide_local']:.4f}")
            with st.expander("Ver Vetor de Features & Gradientes"):
                st.write("**Vetor de Entrada [0..1]:**", res["nn"].get("features_vetor", {}))
                st.write("**Derivadas Parciais ∂P/∂x:**", res["nn"]["sensibilidade_features"])

            st.subheader(f"📝 Currículo Adaptado ({res['llm'].provider})")
            try:
                parsed = json.loads(res["llm"].content)
                st.metric("Score ATS Estimado", f"{parsed.get('score_ats_estimado', 0)}/100")
                st.success(f"**Keywords Presentes:** {', '.join(parsed.get('palavras_chave_presentes', []))}")
                st.warning(f"**Gaps Identificados:** {', '.join(parsed.get('palavras_chave_faltantes', []))}")
                if parsed.get("justificativa_tecnica"):
                    st.info(parsed["justificativa_tecnica"])

                cv_final_md = parsed.get("curriculo_adaptado_md", "")
                d1, d2 = st.columns(2)
                d1.download_button(
                    label="⬇️ Baixar CV (.docx)",
                    data=build_docx_from_markdown(cv_final_md),
                    file_name=f"CV_ATS_{user_id}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
                d2.download_button(
                    label="⬇️ Baixar CV (.md)",
                    data=cv_final_md.encode("utf-8"),
                    file_name=f"CV_ATS_{user_id}.md",
                    mime="text/markdown",
                )
                st.markdown("---")
                st.markdown(cv_final_md)
            except Exception:
                st.code(res["llm"].content)

with tab2:
    st.subheader(f"🤖 Motor de Busca Individual — {active_user['nome_exibicao']}")
    agent_individual = JobSearchAgent()
    auto_roles = agent_individual.infer_queries_from_cv(cv_mestre)
    saved_queries = active_user["cargos_preferidos"].strip() or ", ".join(auto_roles)

    st.info(f"🧠 **Sugestão extraída do seu CV atual:** {', '.join(auto_roles)}")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        cargos_user = st.text_input(
            "Seus cargos/palavras-chave de busca:",
            value=saved_queries,
            key=f"q_search_{user_id}",
        )
    with c2:
        mod_options = ["Remoto ou Híbrido", "Remoto", "Híbrido", "Todos"]
        mod_idx = mod_options.index(active_user["modalidade_preferida"]) if active_user["modalidade_preferida"] in mod_options else 0
        modalidade_user = st.selectbox("Modalidade preferida:", mod_options, index=mod_idx, key=f"mod_{user_id}")
    with c3:
        reg_options = ["Brasil", "Global / LATAM"]
        reg_idx = reg_options.index(active_user["regiao_preferida"]) if active_user["regiao_preferida"] in reg_options else 0
        regiao_user = st.selectbox("Localização:", reg_options, index=reg_idx, key=f"reg_{user_id}")

    c4, c5 = st.columns(2)
    with c4:
        min_match_user = st.slider(
            "Corte mínimo de aderência (Rede Neural %):",
            0, 90, int(active_user["corte_minimo_nn"] or 25),
            key=f"slider_m_{user_id}",
        )
    with c5:
        qtd_user = st.slider("Máximo de vagas:", 3, 20, 10, key=f"slider_q_{user_id}")

    b_save, b_run = st.columns([1, 2])
    with b_save:
        if st.button("💾 Salvar Minhas Preferências de Busca", key=f"save_pref_{user_id}"):
            with get_connection() as conn:
                conn.execute(
                    """
                    UPDATE users_profiles
                    SET cargos_preferidos = ?, modalidade_preferida = ?, regiao_preferida = ?, corte_minimo_nn = ?
                    WHERE user_id = ?
                    """,
                    (cargos_user, modalidade_user, regiao_user, min_match_user, user_id),
                )
                conn.commit()
            st.success("Preferências individuais salvas!")

    with b_run:
        if st.button("🔎 Executar Minha Busca Individual Agora", type="primary", key=f"run_search_{user_id}"):
            queries_list = [q.strip() for q in cargos_user.split(",") if q.strip()]
            with st.spinner(f"Buscando vagas sob medida para {active_user['nome_exibicao']}..."):
                coletadas, funil = agent_individual.search_smart_jobs(
                    queries=queries_list,
                    cv_text=cv_mestre,
                    modalidade=modalidade_user,
                    regiao=regiao_user,
                    min_match_pct=min_match_user,
                    limit=qtd_user,
                )
            st.session_state[f"jobs_{user_id}"] = coletadas
            st.session_state[f"stats_{user_id}"] = funil

    if st.session_state.get(f"stats_{user_id}"):
        f = st.session_state[f"stats_{user_id}"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Coletadas (APIs)", f["coletadas_brutas"])
        s2.metric("Fora de Região", f["descartadas_regiao"])
        s3.metric("Fora de Modalidade", f["descartadas_modalidade"])
        s4.metric("Aprovadas no Seu Ranking", f["aprovadas_finais"])

    if st.session_state.get(f"jobs_{user_id}"):
        jobs_list = st.session_state[f"jobs_{user_id}"]
        st.dataframe(
            [
                {
                    "Match NN (%)": f"{j['match_nn_pct']}%",
                    "Cargo": j["titulo"],
                    "Empresa": j["empresa"],
                    "Localização": j["localizacao"],
                    "Modalidade": j["modalidade"],
                    "Fonte": j["fonte"],
                    "Link": j["url"],
                }
                for j in jobs_list
            ],
            use_container_width=True,
        )

        options = {f"[{j['match_nn_pct']}%] {j['titulo']} — {j['empresa']} ({j['modalidade']})": j for j in jobs_list}
        chosen_label = st.selectbox("Selecione uma vaga para adaptar seu currículo:", list(options.keys()), key=f"sel_j_{user_id}")
        if st.button("📥 Enviar Vaga para Aba 1 (Gerar Meu CV)", key=f"load_j_{user_id}"):
            chosen = options[chosen_label]
            st.session_state[f"sel_title_{user_id}"] = chosen["titulo"]
            st.session_state[f"sel_comp_{user_id}"] = chosen["empresa"]
            st.session_state[f"sel_url_{user_id}"] = chosen["url"]
            st.session_state[f"sel_desc_{user_id}"] = chosen["descricao_limpa"]
            st.success("Vaga carregada no seu painel! Vá para a Aba 1 e gere seu currículo.")

with tab3:
    st.subheader(f"📈 CRM Individual & Tabela Verdade — {active_user['nome_exibicao']}")
    with get_connection() as conn:
        matches = conn.execute(
            """
            SELECT g.match_id, g.vaga_id, s.titulo_normalizado, s.empresa, g.probabilidade_match_nn,
                   g.status_candidatura, g.target_entrevista
            FROM gold_ground_truth_matches g
            JOIN silver_vagas_limpas s ON g.vaga_id = s.vaga_id
            WHERE g.user_id = ?
            ORDER BY g.atualizado_em DESC
            """,
            (user_id,),
        ).fetchall()

    if matches:
        st.dataframe([dict(m) for m in matches], use_container_width=True)
        match_map = {f"{m['titulo_normalizado']} — {m['empresa']} ({m['match_id']})": m["match_id"] for m in matches}
        sel_match_label = st.selectbox("Selecione sua candidatura:", list(match_map.keys()), key=f"crm_sel_{user_id}")
        novo_status = st.selectbox("Resultado real:", ["aplicado", "entrevista", "rejeitado"], key=f"crm_st_{user_id}")
        if st.button("Salvar Meu Feedback na Tabela Verdade", key=f"crm_btn_{user_id}"):
            target_val = 1 if novo_status == "entrevista" else (0 if novo_status == "rejeitado" else None)
            with get_connection() as conn:
                conn.execute(
                    "UPDATE gold_ground_truth_matches SET status_candidatura = ?, target_entrevista = ? WHERE match_id = ?",
                    (novo_status, target_val, match_map[sel_match_label]),
                )
                conn.commit()
            st.success("Feedback salvo!")
            st.rerun()
    else:
        st.info("Você ainda não gerou currículos adaptados neste perfil.")

    if st.button("🧠 Retreinar Rede Neural TensorFlow com Tabela Verdade", key=f"retrain_{user_id}"):
        nn = NeuralMatchPredictor()
        stats = nn.train_from_gold_truth(epochs=40)
        st.success(f"Modelo retreinado! Métricas: {stats}")

with tab4:
    st.subheader("🛡️ Auditoria de Guardrails (R5) & Telemetria de Prompts (R4)")
    with get_connection() as conn:
        silver_stats = conn.execute(
            "SELECT COUNT(*) as total, SUM(flag_injection_detectado) as bloqueios FROM silver_vagas_limpas"
        ).fetchone()
        telemetry = conn.execute("SELECT * FROM gold_llm_telemetry ORDER BY criado_em DESC LIMIT 20").fetchall()

    c1, c2 = st.columns(2)
    c1.metric("Vagas Processadas na Camada Silver", silver_stats["total"] or 0)
    c2.metric("Ataques de Prompt Injection Bloqueados", silver_stats["bloqueios"] or 0)
    if telemetry:
        st.dataframe([dict(t) for t in telemetry], use_container_width=True)
