from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from flagembedding import FlagReranker

from bm25_index import BM25Index
from vector_store import VectorStore
from config import Config


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_index: BM25Index):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        try:
            self.reranker = FlagReranker(Config.RERANKER_MODEL, use_fp16=True)
        except Exception:
            self.reranker = None

    def _vector_search(
        self, query: str, k: int
    ) -> List[Tuple[Document, float, str]]:
        results = self.vector_store.similarity_search(query, k=k)
        return [(doc, score, "vector") for doc, score in results]

    def _bm25_search(
        self, query: str, k: int
    ) -> List[Tuple[Document, float, str]]:
        results = self.bm25_index.search(query, k=k)
        return [(doc, score, "bm25") for doc, score in results]

    def _merge_candidates(
        self,
        vector_results: List[Tuple[Document, float, str]],
        bm25_results: List[Tuple[Document, float, str]],
    ) -> List[Tuple[Document, Dict[str, float]]]:
        doc_map: Dict[str, Tuple[Document, Dict[str, float]]] = {}

        for doc, score, source in vector_results:
            key = doc.page_content
            if key not in doc_map:
                doc_map[key] = (doc, {"vector": 0.0, "bm25": 0.0})
            doc_map[key][1]["vector"] = max(doc_map[key][1]["vector"], score)

        for doc, score, source in bm25_results:
            key = doc.page_content
            if key not in doc_map:
                doc_map[key] = (doc, {"vector": 0.0, "bm25": 0.0})
            doc_map[key][1]["bm25"] = max(doc_map[key][1]["bm25"], score)

        return [(doc, scores) for doc, scores in doc_map.values()]

    def _fuse_scores(
        self,
        candidates: List[Tuple[Document, Dict[str, float]]],
    ) -> List[Tuple[Document, float]]:
        fused = []
        for doc, scores in candidates:
            v_score = scores.get("vector", 0.0)
            b_score = scores.get("bm25", 0.0)
            fused_score = 0.6 * v_score + 0.4 * b_score
            fused.append((doc, fused_score))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    def _rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int,
    ) -> List[Tuple[Document, float]]:
        if self.reranker is None or not candidates:
            return candidates[:top_k]

        rerank_candidates = candidates[: max(Config.RERANK_TOP_K, top_k)]
        pairs = [[query, doc.page_content] for doc, _ in rerank_candidates]
        try:
            rerank_scores = self.reranker.compute_score(pairs, normalize=True)
        except Exception:
            return candidates[:top_k]

        reranked = []
        for (doc, orig_score), rerank_score in zip(rerank_candidates, rerank_scores):
            final_score = 0.7 * float(rerank_score) + 0.3 * orig_score
            reranked.append((doc, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]

    def _expand_to_parent_docs(
        self,
        child_results: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float, Optional[Document]]]:
        parent_ids = []
        for doc, score in child_results:
            parent_id = doc.metadata.get("parent_id")
            if parent_id:
                parent_ids.append(parent_id)

        parent_docs_map: Dict[str, Document] = {}
        if parent_ids:
            parent_docs_map = self.vector_store.get_parent_docs(parent_ids)

        expanded = []
        seen_parent_ids: Dict[str, int] = {}
        for doc, score in child_results:
            parent_id = doc.metadata.get("parent_id")
            parent_doc = parent_docs_map.get(parent_id) if parent_id else None

            if parent_id and parent_id in seen_parent_ids:
                continue

            if parent_doc:
                seen_parent_ids[parent_id] = len(expanded)
                expanded.append((parent_doc, score, doc))
            else:
                expanded.append((doc, score, None))

        return expanded

    def search(
        self,
        query: str,
        vector_k: int = None,
        bm25_k: int = None,
        top_k: int = None,
    ) -> List[Tuple[Document, float, Optional[Document]]]:
        vector_k = vector_k or Config.VECTOR_TOP_K
        bm25_k = bm25_k or Config.BM25_TOP_K
        top_k = top_k or Config.FINAL_TOP_K

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_vector = executor.submit(self._vector_search, query, vector_k)
            future_bm25 = executor.submit(self._bm25_search, query, bm25_k)

            vector_results = future_vector.result()
            bm25_results = future_bm25.result()

        candidates = self._merge_candidates(vector_results, bm25_results)
        if not candidates:
            return []

        fused = self._fuse_scores(candidates)
        reranked = self._rerank(query, fused, top_k)
        expanded = self._expand_to_parent_docs(reranked)
        return expanded
