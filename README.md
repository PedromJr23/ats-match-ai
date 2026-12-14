# 🎯 ATS Match AI — Engenharia Generativa & Busca Individualizada

**Plataforma Multi-Tenant de Otimização de Currículos para Sistemas ATS, Triagem Neural e Busca Autônoma de Vagas**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Community_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-MLP_Sigmoid-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gemini AI](https://img.shields.io/badge/Google_Gemini-GenAI_SDK-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

---

## 📋 Visão Geral

O **ATS Match AI** é uma plataforma de engenharia de dados e inteligência artificial aplicada à recolocação profissional e recrutamento técnico. Projetado sob arquitetura **Multi-Tenant (Multiusuário Isolado)**, o sistema permite que cada candidato mantenha seu próprio perfil, currículo mestre, motor de busca personalizado, pipeline de candidaturas (CRM) e retreino contínuo de aderência.

O projeto integra **Engenharia de Dados (Arquitetura Medalhão)**, **RAG (Retrieval-Augmented Generation)**, **Engenharia de Prompt Estruturada (Framework CRISP v3 com Zero Alucinação)**, **Deep Learning (Rede Neural MLP Sigmóide com explicabilidade por gradientes)** e **Guardrails contra Prompt Injection**.

---

## 🏗️ Arquitetura da Solução

```mermaid
flowchart TD
    UI["🖥️ Interface Multi-Tenant (Streamlit)"] --> B[("🥉 BRONZE: Dados Brutos Imutáveis")]
    AGENT["🤖 Agente de Busca (Gupy / GitHub / Remotive)"] --> B
    B --> S[("🥈 SILVER: Sanitização & Guardrail R5")]
    S --> RAG["🔍 RAG (Chunking Semântico CV)"]
    S --> NN["📈 Rede Neural MLP (Sigmóide + Gradientes)"]
    RAG --> LLM["⚡ LLM Router (CRISP v3 + JSON Schema)"]
    S --> LLM
    NN & LLM --> G[("🥇 GOLD: Tabela Verdade, CRM & Telemetria R4")]
    G -->|"Feedback Loop (Entrevista / Rejeitado)"| NN

🚀 Pilares TécnicosMulti-Tenant Isolado (users_profiles): Isolamento completo por user_id com currículos, buscas e histórico de candidaturas independentes.Arquitetura Medalhão (src/data_eng/): Camadas Bronze (dados brutos), Silver (limpeza e sanitização anti-injection) e Gold (features ML, telemetria R4 e CRM de retreino).Rede Neural TensorFlow (src/ml_model/): MLP com saída Sigmóide $P(y=1 \mid x)$ sobre 5 features normalizadas e cálculo de sensibilidade por gradientes (tf.GradientTape).CRISP v3 & RAG (src/prompts/, src/rag/): Recuperação semântica de trechos do currículo com geração estruturada em JSON e exportação nativa para .docx e .md sem alucinação de experiências.Guardrails & Avaliação (src/data_eng/guardrails.py, src/evaluation/): Proteção contra Prompt Injection (R5), telemetria de latência/tokens (R4) e suíte automatizada de testes.
ats-match-ai/
├── app/streamlit_app.py           # Interface Multi-Tenant (4 abas operacionais)
├── data/03_gold/                  # Casos de teste para avaliação automatizada
├── src/
│   ├── agents/                    # Agente de busca multi-fonte + ranking neural
│   ├── data_eng/                  # Banco SQLite Medalhão, Guardrails R5 e LLM Router
│   ├── evaluation/                # Eval Runner (validação de qualidade e grounding)
│   ├── ml_model/                  # Extrator de features, MLP Sigmóide e Gradientes
│   ├── prompts/                   # Biblioteca versionada CRISP v3
│   └── rag/                       # Indexação e recuperação semântica do CV
├── streamlit_app.py               # Entrypoint raiz para Streamlit Community Cloud
└── requirements.txt               # Dependências otimizadas (tensorflow-cpu)

git clone [https://github.com/PedromJr23/ats-match-ai.git](https://github.com/PedromJr23/ats-match-ai.git)
cd ats-match-ai
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash)
pip install -r requirements.txt
cp .env.example .env               # Adicione GEMINI_API_KEY="sua_chave"
streamlit run streamlit_app.py
