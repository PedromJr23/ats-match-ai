import re
from typing import List
import numpy as np


class ResumeRAGStore:
    """
    Personalização via RAG (Requisito R3):
    Indexa o Currículo Mestre em chunks semânticos e recupera apenas experiências
    comprovadas para ancorar o LLM e eliminar alucinações.
    """

    def __init__(self, use_embeddings: bool = True):
        self.chunks: List[str] = []
        self.embeddings = None
        self.model = None
        self.use_embeddings = use_embeddings

    def index_resume(self, resume_markdown: str) -> int:
        # Divide o currículo por seções ou tópicos relevantes
        raw_sections = re.split(r"\n(?=#{1,3}\s|\*\s|-\s|[A-ZÁÉÍÓÚÂÊÔÃÕÇ\s]{6,}(?:\n|$))", resume_markdown.strip())
        self.chunks = [s.strip() for s in raw_sections if len(s.strip()) > 25]

        if self.use_embeddings and self.chunks:
            try:
                from sentence_transformers import SentenceTransformer
                import faiss

                self.model = SentenceTransformer("all-MiniLM-L6-v2")
                vectors = self.model.encode(self.chunks, normalize_embeddings=True)
                self.embeddings = np.array(vectors, dtype="float32")
                self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
                self.index.add(self.embeddings)
            except Exception:
                # Fallback leve por sobreposição léxica caso dependências pesadas não estejam instaladas
                self.use_embeddings = False

        return len(self.chunks)

    def retrieve(self, query_job: str, top_k: int = 5) -> List[str]:
        if not self.chunks:
            return []

        if self.use_embeddings and hasattr(self, "index"):
            q_vec = self.model.encode([query_job], normalize_embeddings=True)
            scores, indices = self.index.search(np.array(q_vec, dtype="float32"), min(top_k, len(self.chunks)))
            return [self.chunks[i] for i in indices[0] if i != -1]

        # Fallback determinístico por interseção de termos (Jaccard/TF)
        query_tokens = set(re.findall(r"\w{3,}", query_job.lower()))
        scored = []
        for chunk in self.chunks:
            chunk_tokens = set(re.findall(r"\w{3,}", chunk.lower()))
            overlap = len(query_tokens.intersection(chunk_tokens))
            scored.append((overlap, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]
