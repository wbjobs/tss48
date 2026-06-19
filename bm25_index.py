import os
import pickle
import re
from typing import Dict, List, Tuple

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config import Config


class BM25Index:
    def __init__(self):
        Config.ensure_dirs()
        self.index_path = os.path.join(Config.BM25_INDEX_DIR, "bm25_index.pkl")
        self.docs_path = os.path.join(Config.BM25_INDEX_DIR, "docs.pkl")
        self._stopwords = self._load_stopwords()
        self._load()

    def _load_stopwords(self) -> set:
        default = set(
            list("的一是了在有和就不人都一一个上也很到说要去你会着没有看好这我他她它们那这个那么之而与及或")
            + [
                "the",
                "a",
                "an",
                "is",
                "are",
                "was",
                "were",
                "be",
                "been",
                "being",
                "have",
                "has",
                "had",
                "do",
                "does",
                "did",
                "will",
                "would",
                "could",
                "should",
                "may",
                "might",
                "can",
                "shall",
                "may",
                "to",
                "of",
                "in",
                "for",
                "on",
                "with",
                "at",
                "by",
                "from",
                "as",
                "into",
                "through",
                "during",
                "before",
                "after",
                "above",
                "below",
                "between",
                "out",
                "off",
                "over",
                "under",
                "again",
                "further",
                "then",
                "once",
                "and",
                "but",
                "or",
                "nor",
                "not",
                "so",
                "yet",
                "both",
                "either",
                "neither",
                "each",
                "every",
                "all",
                "any",
                "few",
                "more",
                "most",
                "other",
                "some",
                "such",
                "no",
                "only",
                "own",
                "same",
                "than",
                "too",
                "very",
                "just",
            ]
        )
        return default

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = []
        for token in jieba.lcut(text):
            token = token.strip()
            if len(token) < 2:
                continue
            if token in self._stopwords:
                continue
            if not re.match(r"^[\u4e00-\u9fa5a-zA-Z0-9]+$", token):
                continue
            tokens.append(token)
        return tokens

    def _load(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(self.docs_path):
            try:
                with open(self.docs_path, "rb") as f:
                    self.documents: List[Document] = pickle.load(f)
                with open(self.index_path, "rb") as f:
                    self.bm25: BM25Okapi = pickle.load(f)
                return
            except Exception:
                pass
        self.documents: List[Document] = []
        self.bm25: BM25Okapi = None

    def _save(self) -> None:
        with open(self.docs_path, "wb") as f:
            pickle.dump(self.documents, f)
        if self.bm25 is not None:
            with open(self.index_path, "wb") as f:
                pickle.dump(self.bm25, f)

    def add_documents(self, documents: List[Document]) -> None:
        self.documents.extend(documents)
        self._rebuild_index()
        self._save()

    def _rebuild_index(self) -> None:
        if not self.documents:
            self.bm25 = None
            return
        corpus = [self._tokenize(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        k: int = 10,
    ) -> List[Tuple[Document, float]]:
        if self.bm25 is None or not self.documents:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
            :k
        ]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], float(scores[idx])))

        if results:
            max_score = max(s for _, s in results)
            if max_score > 0:
                results = [(doc, s / max_score) for doc, s in results]
        return results

    def delete_by_source(self, source_name: str) -> int:
        original_count = len(self.documents)
        self.documents = [
            doc
            for doc in self.documents
            if doc.metadata.get("source") != source_name
        ]
        deleted = original_count - len(self.documents)
        if deleted > 0:
            self._rebuild_index()
            self._save()
        return deleted

    def count(self) -> int:
        return len(self.documents)

    def clear(self) -> None:
        self.documents = []
        self.bm25 = None
        if os.path.exists(self.index_path):
            os.remove(self.index_path)
        if os.path.exists(self.docs_path):
            os.remove(self.docs_path)
