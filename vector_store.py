import uuid
from typing import List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings

from config import Config


class VectorStore:
    def __init__(self):
        Config.ensure_dirs()
        self.embeddings = OllamaEmbeddings(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.EMBEDDING_MODEL,
        )
        self.client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=Config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        ids = []
        texts = []
        metadatas = []
        for doc in documents:
            doc_id = str(uuid.uuid4())
            ids.append(doc_id)
            texts.append(doc.page_content)
            metadata = doc.metadata.copy()
            metadata["doc_id"] = doc_id
            metadatas.append(metadata)

        embeddings = self.embeddings.embed_documents(texts)
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return ids

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[dict] = None,
    ) -> List[Tuple[Document, float]]:
        query_embedding = self.embeddings.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filter if filter else None,
        )

        docs_with_scores = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                doc = Document(
                    page_content=results["documents"][0][i],
                    metadata=results["metadatas"][0][i]
                    if results["metadatas"][0]
                    else {},
                )
                distance = results["distances"][0][i] if results["distances"][0] else 0.0
                score = 1.0 - distance
                docs_with_scores.append((doc, score))
        return docs_with_scores

    def delete_by_source(self, source_name: str) -> int:
        results = self.collection.get(where={"source": source_name})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
        return len(results["ids"]) if results["ids"] else 0

    def count(self) -> int:
        return self.collection.count()

    def get_all_sources(self) -> List[str]:
        results = self.collection.get()
        sources = set()
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
        return sorted(list(sources))

    def clear(self) -> None:
        self.client.delete_collection(Config.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=Config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
