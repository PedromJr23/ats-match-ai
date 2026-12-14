import os
import re
import numpy as np
import tensorflow as tf
from typing import Dict, List
from src.data_eng.database import get_connection

MODEL_PATH = os.path.join("data", "ats_neural_matcher.keras")


class FeatureExtractor:
    """Extrai o vetor de 5 features normalizadas [0, 1] entre Vaga e Currículo."""

    TECH_TOKENS = {
        "python", "sql", "power bi", "etl", "excel", "vba", "aws", "azure", "gcp",
        "spark", "airflow", "tableau", "looker", "machine learning", "ia", "ai",
        "tensorflow", "pytorch", "pandas", "git", "api", "rest", "docker", "kpi",
        "kpis", "bi", "erp", "sap", "totvs", "scrum", "kanban", "agile", "ágil",
        "visio", "bizagi", "bpmn", "lean", "six sigma", "automação", "dados",
    }

    SENIORITY_TOKENS = {
        "sênior", "senior", "especialista", "coordenador", "gerente", "head",
        "líder", "liderança", "gestão", "estratégia", "executivo", "10 anos",
    }

    DOMAIN_TOKENS = {
        "financeiro", "financeiras", "finanças", "controladoria", "fp&a", "orçamento",
        "crédito", "risco", "fintech", "bancário", "operações", "processos",
        "transformação digital", "negócios", "projetos", "supply chain",
    }

    @staticmethod
    def _tokenize(text: str) -> set:
        return set(re.findall(r"[a-zA-ZÀ-ÿ0-9+#&]{2,}", text.lower()))

    @classmethod
    def extract_features(cls, vaga_text: str, cv_text: str) -> np.ndarray:
        vaga_low = vaga_text.lower()
        cv_low = cv_text.lower()

        vaga_tokens = cls._tokenize(vaga_low)
        cv_tokens = cls._tokenize(cv_low)

        if not vaga_tokens or not cv_tokens:
            return np.zeros(5, dtype=np.float32)

        # 1. Similaridade geral (Jaccard ponderado pelo tamanho da vaga)
        overlap = len(vaga_tokens & cv_tokens)
        sim_geral = min(1.0, overlap / max(1, min(len(vaga_tokens), 45)))

        # 2. Skills técnicas
        vaga_tech = {t for t in cls.TECH_TOKENS if t in vaga_low}
        cv_tech = {t for t in cls.TECH_TOKENS if t in cv_low}
        sim_tech = len(vaga_tech & cv_tech) / max(1, len(vaga_tech)) if vaga_tech else min(1.0, len(cv_tech) / 6.0)

        # 3. Keywords ATS (palavras relevantes >= 4 letras da vaga presentes no CV)
        vaga_kw = {w for w in vaga_tokens if len(w) >= 4}
        kw_overlap = len(vaga_kw & cv_tokens) / max(1, len(vaga_kw))

        # 4. Senioridade
        vaga_sen = {t for t in cls.SENIORITY_TOKENS if t in vaga_low}
        cv_sen = {t for t in cls.SENIORITY_TOKENS if t in cv_low}
        sen_fit = len(vaga_sen & cv_sen) / max(1, len(vaga_sen)) if vaga_sen else min(1.0, len(cv_sen) / 3.0)

        # 5. Domínio de negócio
        vaga_dom = {t for t in cls.DOMAIN_TOKENS if t in vaga_low}
        cv_dom = {t for t in cls.DOMAIN_TOKENS if t in cv_low}
        dom_fit = len(vaga_dom & cv_dom) / max(1, len(vaga_dom)) if vaga_dom else min(1.0, len(cv_dom) / 4.0)

        return np.array([sim_geral, sim_tech, kw_overlap, sen_fit, dom_fit], dtype=np.float32)


class NeuralMatchPredictor:
    """Rede Neural Densa (MLP) com saída Sigmóide e explicabilidade por derivadas parciais."""

    FEATURE_NAMES = [
        "similaridade_geral",
        "skills_tecnicas",
        "keywords_ats",
        "senioridade",
        "dominio",
    ]

    def __init__(self):
        os.makedirs("data", exist_ok=True)
        if os.path.exists(MODEL_PATH):
            self.model = tf.keras.models.load_model(MODEL_PATH)
        else:
            self.model = self._build_model()
            self.train_from_gold_truth(epochs=40)

    def _build_model(self) -> tf.keras.Model:
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(5,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def _generate_calibrated_priors(self, n_samples: int = 300):
        rng = np.random.default_rng(42)
        X = rng.uniform(0.05, 0.95, size=(n_samples, 5)).astype(np.float32)
        weights = np.array([0.25, 0.30, 0.20, 0.10, 0.15], dtype=np.float32)
        score = X @ weights
        probs = 1.0 / (1.0 + np.exp(-8.0 * (score - 0.45)))
        y = (rng.uniform(0, 1, size=n_samples) < probs).astype(np.float32)
        return X, y

    def train_from_gold_truth(self, epochs: int = 40) -> Dict:
        X_prior, y_prior = self._generate_calibrated_priors(300)

        real_X, real_y = [], []
        try:
            with get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT cosine_similarity_geral, cosine_similarity_skills,
                           ats_keyword_overlap, seniority_fit_score, domain_fit_score,
                           target_entrevista
                    FROM gold_ground_truth_matches
                    WHERE target_entrevista IS NOT NULL
                    """
                ).fetchall()
                for r in rows:
                    real_X.append([
                        r["cosine_similarity_geral"],
                        r["cosine_similarity_skills"],
                        r["ats_keyword_overlap"],
                        r["seniority_fit_score"],
                        r["domain_fit_score"],
                    ])
                    real_y.append(float(r["target_entrevista"]))
        except Exception:
            pass

        if real_X:
            # Dá peso 5x maior às amostras reais da Tabela Verdade (Gold)
            X_real_rep = np.repeat(np.array(real_X, dtype=np.float32), 5, axis=0)
            y_real_rep = np.repeat(np.array(real_y, dtype=np.float32), 5, axis=0)
            X_train = np.vstack([X_prior, X_real_rep])
            y_train = np.concatenate([y_prior, y_real_rep])
        else:
            X_train, y_train = X_prior, y_prior

        self.model = self._build_model()
        history = self.model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
        self.model.save(MODEL_PATH)

        return {
            "amostras_reais_gold": len(real_X),
            "loss_final": round(float(history.history["loss"][-1]), 4),
            "acuracia_final": round(float(history.history["accuracy"][-1]), 4),
        }

    def predict_with_gradients(self, features: np.ndarray) -> Dict:
        x_tensor = tf.convert_to_tensor(features.reshape(1, 5), dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x_tensor)
            prob_tensor = self.model(x_tensor, training=False)

        grads = tape.gradient(prob_tensor, x_tensor).numpy()[0]
        prob = float(prob_tensor.numpy()[0][0])
        sigmoid_deriv = prob * (1.0 - prob)

        sensibilidade = {
            name: round(float(g), 4)
            for name, g in zip(self.FEATURE_NAMES, grads)
        }

        return {
            "probabilidade_match": round(prob, 4),
            "derivada_sigmoide_local": round(sigmoid_deriv, 4),
            "features_vetor": {
                name: round(float(v), 4)
                for name, v in zip(self.FEATURE_NAMES, features)
            },
            "sensibilidade_features": sensibilidade,
        }


if __name__ == "__main__":
    predictor = NeuralMatchPredictor()
    metrics = predictor.train_from_gold_truth(epochs=40)
    print("Treino calibrado concluído:", metrics)
