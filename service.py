import os
import pickle
import re
import torch
import numpy as np
from typing import Any
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import settings

class HybridRetrieverService:
    def __init__(self, documents: list[Document] | None = None, rebuild_cache: bool = False):
        self.documents = documents or []
        self.embeddings = None
        self.vectorstore = None
        self.bm25 = None
        
        # Initialize
        self._initialize_embeddings()
        
        if self.documents:
            if not rebuild_cache and self._load_cache():
                pass # Loaded from cache
            else:
                self._build_index()
                self._save_cache()
        else:
            # Try to load existing cache if no docs provided
            self._load_cache()

    def _initialize_embeddings(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )

    def _build_index(self):
        if not self.documents:
            return
            
        # 1. FAISS
        batch_size = 32
        first_batch = self.documents[:batch_size]
        self.vectorstore = FAISS.from_documents(first_batch, self.embeddings)
        
        for i in range(batch_size, len(self.documents), batch_size):
            batch = self.documents[i:i+batch_size]
            self.vectorstore.add_documents(batch)
        
        # 2. BM25
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r'\w+', text.lower())

    def _save_cache(self):
        if not os.path.exists(settings.CACHE_DIR):
            os.makedirs(settings.CACHE_DIR)
            
        self.vectorstore.save_local(settings.FAISS_INDEX_PATH)
        
        with open(settings.BM25_PATH, "wb") as f:
            pickle.dump({"bm25": self.bm25, "docs": self.documents}, f)

    def _load_cache(self) -> bool:
        if not os.path.exists(settings.FAISS_INDEX_PATH) or not os.path.exists(settings.BM25_PATH):
            return False
            
        try:
            self.vectorstore = FAISS.load_local(
                settings.FAISS_INDEX_PATH, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            
            with open(settings.BM25_PATH, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.documents = data["docs"]
            return True
        except Exception as e:
            print(f"Cache load failed: {e}")
            return False

    def semantic_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        if not self.vectorstore: return []
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        results = []
        for doc, score in docs_and_scores:
            similarity = 1.0 / (1.0 + score)
            results.append((doc, similarity))
        return results

    def lexical_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        if not self.bm25: return []
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        doc_scores = list(zip(self.documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        return doc_scores[:k]

class RerankerService:
    _instance = None
    
    def __init__(self):
        self.model = None
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = CrossEncoder(settings.CROSS_ENCODER_MODEL, device=device)
        except Exception as e:
            print(f"Reranker init error: {e}")

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank(self, query: str, documents: list[Document], top_k: int = 3) -> list[tuple[Document, float]]:
        if not self.model or not documents:
            return [(doc, 0.0) for doc in documents[:top_k]]
            
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self.model.predict(pairs)
        
        results = list(zip(documents, scores))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

def normalize_scores(scores: list[float]) -> list[float]:
    if not scores: return []
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

_retriever: HybridRetrieverService | None = None

def get_retriever() -> HybridRetrieverService:
    """Return the shared retriever. The embedding model and the index are loaded once, not on every request."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetrieverService()
    return _retriever

def set_retriever(retriever: HybridRetrieverService) -> None:
    """Replace the shared retriever, for example after /index rebuilds the index."""
    global _retriever
    _retriever = retriever

def hybrid_retrieve(query: str, top_k: int = 3, semantic_weight: float = 0.7, lexical_weight: float = 0.3, enable_rerank: bool = True) -> dict[str, Any]:
    retriever = get_retriever()
    
    # Increase candidate count for merging
    k_candidates = top_k * 4
    
    semantic = retriever.semantic_search(query, k=k_candidates)
    lexical = retriever.lexical_search(query, k=k_candidates)
    
    doc_map = {}
    
    # Process Semantic
    if semantic:
        sem_scores = [s for _, s in semantic]
        norm_sem = normalize_scores(sem_scores)
        for i, (doc, _) in enumerate(semantic):
            doc_id = doc.metadata.get("id", str(hash(doc.page_content)))
            if doc_id not in doc_map:
                doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0}
            doc_map[doc_id]["sem"] = norm_sem[i]

    # Process Lexical
    if lexical:
        lex_scores = [s for _, s in lexical]
        norm_lex = normalize_scores(lex_scores)
        for i, (doc, _) in enumerate(lexical):
            doc_id = doc.metadata.get("id", str(hash(doc.page_content)))
            if doc_id not in doc_map:
                doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0}
            doc_map[doc_id]["lex"] = norm_lex[i]
            
    merged = []
    for doc_data in doc_map.values():
        final_score = (semantic_weight * doc_data["sem"]) + (lexical_weight * doc_data["lex"])
        merged.append((doc_data["doc"], final_score))
        
    merged.sort(key=lambda x: x[1], reverse=True)
    results = merged[:k_candidates]
    
    trace = ["Retrieval(Hybrid)", "Merge"]
    
    if enable_rerank:
        reranker = RerankerService.get_instance()
        reranked = reranker.rerank(query, [d for d, s in results], top_k=top_k)
        docs = [d for d, s in reranked]
        scores = [float(s) for d, s in reranked]
        trace.append("Rerank(CrossEncoder)")
    else:
        results = results[:top_k]
        docs = [d for d, s in results]
        scores = [float(s) for d, s in results]
        
    return {
        "documents": docs,
        "scores": scores,
        "trace": trace
    }
