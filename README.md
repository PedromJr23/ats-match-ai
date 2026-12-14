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
