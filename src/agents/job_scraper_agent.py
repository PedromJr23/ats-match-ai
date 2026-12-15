import re
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Tuple
from src.data_eng.medallion_pipeline import MedallionPipeline
from src.data_eng.database import get_connection
from src.ml_model.neural_matcher import FeatureExtractor, NeuralMatchPredictor


class JobSearchAgent:
    """
    Agente Multi-Fonte de Busca de Vagas (Brasil • Remoto / Híbrido):
    - Fontes: Gupy Brasil, Repositórios Abertos Tech/Dados Brasil (GitHub API),
      Remotive (Worldwide/Americas/Brazil) e Jobicy API.
    - Filtra restrições geográficas (exclui US-Only / EU-Only), modalidade e ranqueia
      pela Rede Neural Sigmóide (TensorFlow).
    """

    RESTRICTED_REGION_PATTERNS = re.compile(
        r"\b(us only|u\.s\. only|usa only|united states only|must reside in the us|"
        r"us citizens only|us remote|uk only|europe only|eu only|canada only|emea only)\b",
        re.IGNORECASE,
    )

    BRAZIL_LATAM_ALLOWED = (
        "brasil", "brazil", "são paulo", "sao paulo", "rio de janeiro", "curitiba",
        "belo horizonte", "porto alegre", "campinas", "latam", "latin america",
        "south america", "americas", "worldwide", "anywhere", "global", "remoto", "remote", "híbrido", "hibrido"
    )

    def __init__(self):
        self.pipeline = MedallionPipeline()
        self.nn = NeuralMatchPredictor()
        self.browser_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        }

    def fetch_from_url(self, url: str) -> str:
        clean_url = url.strip().splitlines()[0].strip()
        if not clean_url.startswith(("http://", "https://")):
            if "." in clean_url and " " not in clean_url:
                clean_url = "https://" + clean_url
            else:
                raise ValueError("O valor informado no campo URL não é um link válido. Cole o texto no campo 'Descrição completa da vaga'.")
        resp = requests.get(clean_url, headers=self.browser_headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()[:12000]

    @staticmethod
    def infer_queries_from_cv(cv_text: str) -> List[str]:
        cv_low = cv_text.lower()
        candidates = [
            ("dados", "Dados"),
            ("financeir", "Operações Financeiras"),
            ("processos", "Processos"),
            ("business intelligence", "Business Intelligence"),
            ("power bi", "BI"),
            ("projetos", "Projetos"),
            ("transformação digital", "Transformação Digital"),
            ("controladoria", "Controladoria"),
            ("operações", "Operações"),
        ]
        found = []
        for key, label in candidates:
            if key in cv_low and label not in found:
                found.append(label)
        return found[:4] if found else ["Dados", "Operações", "Processos"]

    def _is_eligible_location(self, title: str, location: str, desc: str, target_region: str) -> bool:
        combined = f"{title} {location} {desc[:800]}"
        if self.RESTRICTED_REGION_PATTERNS.search(combined):
            return False
        if target_region == "Brasil":
            loc_low = (location or "").lower().strip()
            if not loc_low:
                return True
            return any(token in loc_low for token in self.BRAZIL_LATAM_ALLOWED)
        return True

    def _search_gupy_brazil(self, query: str, limit: int = 12) -> List[Dict]:
        url = "https://portal.api.gupy.io/api/job"
        params = {"name": query, "limit": limit, "offset": 0}
        headers = {
            **self.browser_headers,
            "Origin": "https://portal.gupy.io",
            "Referer": "https://portal.gupy.io/",
        }
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=12)
            if resp.status_code != 200:
                return []
            data = resp.json().get("data", [])
            results = []
            for item in data:
                wp = str(item.get("workplaceType", "")).lower()
                is_remote = item.get("isRemoteWork", False)
                if wp == "remote" or is_remote:
                    mod_label = "Remoto"
                elif wp == "hybrid":
                    mod_label = "Híbrido"
                else:
                    mod_label = "Presencial"

                city = item.get("city") or ""
                state = item.get("state") or ""
                loc = f"{city} - {state}".strip(" -") or "Brasil"
                desc_html = item.get("description") or ""
                desc_clean = BeautifulSoup(desc_html, "html.parser").get_text(" ", strip=True)

                results.append({
                    "titulo": item.get("name", "Vaga Gupy"),
                    "empresa": item.get("careerPageName", "Empresa Brasil"),
                    "localizacao": f"{loc} (Brasil)",
                    "modalidade": mod_label,
                    "url": item.get("jobUrl", ""),
                    "descricao": desc_clean,
                    "fonte": "Gupy Brasil",
                })
            return results
        except Exception:
            return []

    def _search_github_br_jobs(self, query: str, limit: int = 10) -> List[Dict]:
        """Consulta repositórios públicos brasileiros de vagas (Dados, Product, Backend, QA)."""
        repos = [
            "backend-br/vagas",
            "datascience-br/vagas",
            "frontendbr/vagas",
        ]
        results = []
        q_low = query.lower()
        for repo in repos:
            api_url = f"https://api.github.com/repos/{repo}/issues"
            params = {"state": "open", "per_page": 25}
            try:
                resp = requests.get(api_url, params=params, headers=self.browser_headers, timeout=10)
                if resp.status_code != 200:
                    continue
                for issue in resp.json():
                    if "pull_request" in issue:
                        continue
                    title = issue.get("title", "")
                    body = issue.get("body") or ""
                    labels = " ".join(lbl.get("name", "") for lbl in issue.get("labels", []))
                    full_text = f"{title} {labels} {body[:1200]}".lower()

                    if q_low not in full_text and not any(w in title.lower() for w in q_low.split()):
                        continue

                    if "híbrido" in full_text or "hibrido" in full_text:
                        mod = "Híbrido"
                    elif "remoto" in full_text or "remote" in full_text or "home office" in full_text:
                        mod = "Remoto"
                    else:
                        mod = "Presencial"

                    company_match = re.search(r"@([A-Za-z0-9_-]+)", title)
                    empresa = company_match.group(1) if company_match else repo.split("/")[0]

                    results.append({
                        "titulo": title,
                        "empresa": empresa,
                        "localizacao": "Brasil",
                        "modalidade": mod,
                        "url": issue.get("html_url", ""),
                        "descricao": re.sub(r"\s+", " ", body).strip()[:6000],
                        "fonte": f"GitHub ({repo})",
                    })
                    if len(results) >= limit:
                        return results
            except Exception:
                continue
        return results

    def _search_remotive_filtered(self, query: str, limit: int = 10) -> List[Dict]:
        api_url = f"https://remotive.com/api/remote-jobs?search={query}"
        try:
            resp = requests.get(api_url, headers=self.browser_headers, timeout=12)
            if resp.status_code != 200:
                return []
            jobs = resp.json().get("jobs", [])
            q_tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]{3,}", query.lower()))
            results = []
            for job in jobs:
                title = job.get("title", "")
                loc = job.get("candidate_required_location") or "Worldwide"
                clean_desc = BeautifulSoup(job.get("description", ""), "html.parser").get_text(" ", strip=True)

                title_low = title.lower()
                if q_tokens and not any(tok in title_low for tok in q_tokens):
                    continue

                if not self._is_eligible_location(title, loc, clean_desc, "Brasil"):
                    continue

                results.append({
                    "titulo": title,
                    "empresa": job.get("company_name", "Empresa Global"),
                    "localizacao": f"{loc} (Aceita Brasil)",
                    "modalidade": "Remoto",
                    "url": job.get("url", ""),
                    "descricao": clean_desc,
                    "fonte": "Remotive Global",
                })
                if len(results) >= limit:
                    break
            return results
        except Exception:
            return []

    def search_smart_jobs(
        self,
        queries: List[str],
        cv_text: str,
        modalidade: str = "Remoto ou Híbrido",
        regiao: str = "Brasil",
        min_match_pct: int = 25,
        limit: int = 10,
    ) -> Tuple[List[Dict], Dict[str, int]]:
        """
        Retorna (lista_vagas_ranqueadas, estatisticas_do_funil).
        """
        en_map = {
            "dados": "data",
            "operações financeiras": "financial operations",
            "processos": "process",
            "business intelligence": "business intelligence",
            "bi": "business intelligence",
            "projetos": "project",
            "transformação digital": "digital transformation",
            "operações": "operations",
        }

        raw_pool = []
        for q in queries:
            q_clean = q.strip()
            if not q_clean:
                continue
            raw_pool.extend(self._search_gupy_brazil(q_clean, limit=12))
            raw_pool.extend(self._search_github_br_jobs(q_clean, limit=8))
            q_en = en_map.get(q_clean.lower(), q_clean)
            raw_pool.extend(self._search_remotive_filtered(q_en, limit=8))

        stats = {
            "coletadas_brutas": len(raw_pool),
            "descartadas_duplicadas": 0,
            "descartadas_regiao": 0,
            "descartadas_modalidade": 0,
            "descartadas_corte_nn": 0,
            "aprovadas_finais": 0,
        }

        seen_keys = set()
        ranked_jobs = []

        for item in raw_pool:
            dedup_key = item.get("url") or f"{item['titulo']}_{item['empresa']}"
            if dedup_key in seen_keys:
                stats["descartadas_duplicadas"] += 1
                continue
            seen_keys.add(dedup_key)

            if not self._is_eligible_location(item["titulo"], item["localizacao"], item["descricao"], regiao):
                stats["descartadas_regiao"] += 1
                continue

            if modalidade == "Remoto ou Híbrido":
                if item["modalidade"] not in ("Remoto", "Híbrido"):
                    stats["descartadas_modalidade"] += 1
                    continue
            elif modalidade != "Todos" and item["modalidade"] != modalidade:
                stats["descartadas_modalidade"] += 1
                continue

            desc = item["descricao"] or f"{item['titulo']} - {item['empresa']} ({item['localizacao']})"
            vaga_id = self.pipeline.ingest_to_bronze(desc, fonte=item["fonte"], url=item["url"])
            self.pipeline.process_bronze_to_silver(vaga_id, titulo=item["titulo"], empresa=item["empresa"])

            with get_connection() as conn:
                silver_row = conn.execute(
                    "SELECT texto_sanitizado FROM silver_vagas_limpas WHERE vaga_id = ?",
                    (vaga_id,),
                ).fetchone()

            sanitized = silver_row["texto_sanitizado"] if silver_row else desc
            features = FeatureExtractor.extract_features(sanitized, cv_text)
            nn_res = self.nn.predict_with_gradients(features)
            match_pct = round(nn_res["probabilidade_match"] * 100, 1)

            if match_pct < min_match_pct:
                stats["descartadas_corte_nn"] += 1
                continue

            ranked_jobs.append({
                "vaga_id": vaga_id,
                "match_nn_pct": match_pct,
                "titulo": item["titulo"],
                "empresa": item["empresa"],
                "localizacao": item["localizacao"],
                "modalidade": item["modalidade"],
                "fonte": item["fonte"],
                "url": item["url"],
                "descricao_limpa": sanitized,
            })

        ranked_jobs.sort(key=lambda x: x["match_nn_pct"], reverse=True)
        final_list = ranked_jobs[:limit]
        stats["aprovadas_finais"] = len(final_list)
        return final_list, stats
