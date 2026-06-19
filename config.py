import os
from typing import Optional


class Config:
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))

    PERSIST_DIR: str = os.path.join(BASE_DIR, "data")
    CHROMA_PERSIST_DIR: str = os.path.join(PERSIST_DIR, "chroma")
    BM25_INDEX_DIR: str = os.path.join(PERSIST_DIR, "bm25")
    UPLOAD_DIR: str = os.path.join(PERSIST_DIR, "uploads")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen2.5:7b")

    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    PARENT_CHUNK_SIZE: int = 1500
    PARENT_CHUNK_OVERLAP: int = 200

    VECTOR_TOP_K: int = 20
    BM25_TOP_K: int = 20
    RERANK_TOP_K: int = 5
    FINAL_TOP_K: int = 5

    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    COLLECTION_NAME: str = "rag_documents"

    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048

    MAX_DIALOGUE_HISTORY: int = 20
    DIALOGUE_SUMMARY_INTERVAL: int = 5
    CODE_EXEC_TIMEOUT: int = 10
    CODE_MAX_OUTPUT_LENGTH: int = 4000

    QUERY_CLASSIFIER_MODEL: str = Config.LLM_MODEL
    CLASSIFIER_TEMPERATURE: float = 0.1

    CODE_GENERATOR_MODEL: str = Config.LLM_MODEL
    CODE_GENERATOR_TEMPERATURE: float = 0.2

    CHAT_HISTORY_DIR: str = os.path.join(Config.PERSIST_DIR, "chat_history")

    QUERY_TYPES = {
        "fact": "事实查询",
        "calculation": "计算推理",
        "chat": "闲聊对话",
    }

    @staticmethod
    def ensure_dirs() -> None:
        for d in [
            Config.PERSIST_DIR,
            Config.CHROMA_PERSIST_DIR,
            Config.BM25_INDEX_DIR,
            Config.UPLOAD_DIR,
            Config.CHAT_HISTORY_DIR,
        ]:
            os.makedirs(d, exist_ok=True)
