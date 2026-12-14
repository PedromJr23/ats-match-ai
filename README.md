# 🎯 ATS Match AI — Engenharia Generativa & Busca Individualizada

**Plataforma Multi-Tenant de Otimização de Currículos para Sistemas ATS, Triagem Neural e Busca Autônoma de Vagas**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Community_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-MLP_Sigmoid-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gemini AI](https://img.shields.io/badge/Google_Gemini-GenAI_SDK-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Architecture](https://img.shields.io/badge/Data_Architecture-Medallion-00A86B?style=for-the-badge)]()

---

## 📋 Visão Geral

O **ATS Match AI** é uma plataforma de engenharia de dados e inteligência artificial aplicada à recolocação profissional e recrutamento técnico. Projetado sob arquitetura **Multi-Tenant (Multiusuário Isolado)**, o sistema permite que cada candidato mantenha seu próprio perfil, currículo mestre, motor de busca personalizado, pipeline de candidaturas (CRM) e retreino contínuo de aderência.

O projeto integra **Engenharia de Dados (Arquitetura Medalhão)**, **RAG (Retrieval-Augmented Generation)**, **Engenharia de Prompt Estruturada (Framework CRISP v3 com Zero Alucinação)**, **Deep Learning (Rede Neural MLP Sigmóide com explicabilidade por gradientes)** e **Guardrails contra Prompt Injection**.

---

## 🏗️ Arquitetura da Solução

```mermaid
flowchart TD
    UI["Interface Multi-Tenant (Streamlit)"] --> B[("BRONZE: Dados Brutos Imutaveis")]
    AGENT["Agente de Busca (Gupy / GitHub / Remotive)"] --> B
    B --> S[("SILVER: Sanitizacao e Guardrail R5")]
    S --> RAG["RAG (Chunking Semantico CV)"]
    S --> NN["Rede Neural MLP (Sigmoide + Gradientes)"]
    RAG --> LLM["LLM Router (CRISP v3 + JSON Schema)"]
    S --> LLM
    NN --> G[("GOLD: Tabela Verdade, CRM e Telemetria R4")]
    LLM --> G
    G -->|"Feedback Loop (Entrevista ou Rejeitado)"| NN
```

---

## 🚀 Pilares Técnicos

1. **Multi-Tenant Isolado (`users_profiles`):** Isolamento completo por `user_id` com currículos, buscas e histórico de candidaturas independentes.
2. **Arquitetura Medalhão (`src/data_eng/`):** Camadas **Bronze** (dados brutos imutáveis), **Silver** (limpeza e sanitização anti-injection) e **Gold** (features ML, telemetria R4 e CRM de retreino).
3. **Rede Neural TensorFlow (`src/ml_model/`):** MLP com saída Sigmóide $P(y=1 \mid x)$ sobre 5 features normalizadas e cálculo de sensibilidade por gradientes (`tf.GradientTape`).
4. **CRISP v3 & RAG (`src/prompts/`, `src/rag/`):** Recuperação semântica de trechos do currículo com geração estruturada em JSON e exportação nativa para **`.docx`** e **`.md`** sem alucinação de experiências.
5. **Guardrails & Avaliação (`src/data_eng/guardrails.py`, `src/evaluation/`):** Proteção contra Prompt Injection (R5), telemetria de latência/tokens (R4) e suíte automatizada de testes.

---

## 📂 Estrutura do Projeto

```text
ats-match-ai/
├── app/
│   └── streamlit_app.py           # Interface Multi-Tenant (4 abas operacionais)
├── data/
│   └── 03_gold/
│       └── casos_de_teste.jsonl   # Dataset de referência para avaliação (Eval Runner)
├── src/
│   ├── agents/
│   │   └── job_scraper_agent.py   # Agente de busca multi-fonte + ranking neural
│   ├── data_eng/
│   │   ├── database.py            # DDL e migrações SQLite (Medalhão Multi-Tenant)
│   │   ├── guardrails.py          # Sanitização e detecção de Prompt Injection (R5)
│   │   ├── llm_router.py          # Cliente Gemini GenAI + Telemetria (R4)
│   │   └── medallion_pipeline.py  # Orquestração Bronze -> Silver -> Gold
│   ├── evaluation/
│   │   └── eval_runner.py         # Suite de avaliação automatizada de prompts
│   ├── ml_model/
│   │   └── neural_matcher.py      # Extrator de features, MLP TensorFlow e Gradientes
│   ├── prompts/
│   │   └── crisp_library.py       # Biblioteca versionada de prompts CRISP v3
│   └── rag/
│       └── vector_store.py        # Indexação e recuperação semântica do CV
├── streamlit_app.py               # Entrypoint raiz para Streamlit Community Cloud
├── requirements.txt               # Dependências otimizadas (tensorflow-cpu)
├── .env.example                   # Modelo de variáveis de ambiente
└── .gitignore                     # Proteção de credenciais, .venv e bancos locais
```

---

## ⚙️ Execução Local & Deploy

### 1. Rodando Localmente

```bash
# Clone o repositório
git clone [https://github.com/PedromJr23/ats-match-ai.git](https://github.com/PedromJr23/ats-match-ai.git)
cd ats-match-ai

# Crie e ative o ambiente virtual
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash)
# ou: .venv\Scripts\Activate.ps1   # Windows (PowerShell)

# Instale as dependências
pip install -r requirements.txt

# Configure sua chave da API do Google Gemini
cp .env.example .env
# Edite o .env e defina: GEMINI_API_KEY="sua_chave_aqui"

# Inicie a plataforma
streamlit run streamlit_app.py
```

### 2. Deploy no Streamlit Community Cloud

1. Conecte o repositório `PedromJr23/ats-match-ai` no **Streamlit Community Cloud**.
2. Defina o arquivo principal como `streamlit_app.py` (branch `main`).
3. Em **Advanced settings → Secrets**, adicione:
   ```toml
   GEMINI_API_KEY = "sua_chave_gemini_aqui"
   ```

---

## 🛠️ Stack Tecnológica

| Camada | Tecnologias |
| :--- | :--- |
| **Frontend & UX** | Streamlit, Exportação nativa `.docx` (`python-docx`) e `.md` |
| **IA Generativa & RAG** | Google GenAI SDK (`gemini-2.5-flash` / `gemini-2.5-flash-lite`), Prompts CRISP v3 |
| **Machine Learning** | TensorFlow / Keras (`MLP Sigmóide`), NumPy, Explicabilidade via `GradientTape` |
| **Engenharia de Dados** | SQLite3 (Arquitetura Medalhão Bronze/Silver/Gold), Pydantic |
| **Coleta & Parsing** | BeautifulSoup4, Requests, PyPDF |

---

Desenvolvido por **Pedro M. Jr.** — Projeto Aplicado de Engenharia de IA, Dados & Machine Learning.
