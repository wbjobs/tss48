import os
import shutil
from typing import List, Optional, Tuple

from langchain_core.documents import Document

from bm25_index import BM25Index
from config import Config
from document_processor import DocumentLoader
from hybrid_retriever import HybridRetriever
from rag_generator import RAGGenerator
from vector_store import VectorStore


class RAGSystem:
    def __init__(self):
        Config.ensure_dirs()
        self.doc_loader = DocumentLoader()
        self.vector_store = VectorStore()
        self.bm25_index = BM25Index()
        self.retriever = HybridRetriever(self.vector_store, self.bm25_index)
        self.generator = RAGGenerator()

    def ingest_document(self, file_path: str) -> Tuple[int, str]:
        try:
            source_name = os.path.basename(file_path)
            chunks = self.doc_loader.load_and_split(file_path)
            if not chunks:
                return 0, f"文档 {source_name} 没有可提取的文本内容。"
            for chunk in chunks:
                chunk.metadata["source"] = source_name
            self.vector_store.add_documents(chunks)
            self.bm25_index.add_documents(chunks)
            return len(chunks), f"成功处理文档 {source_name}，共 {len(chunks)} 个文本块。"
        except Exception as e:
            return 0, f"处理文档时出错: {str(e)}"

    def delete_document(self, source_name: str) -> Tuple[int, str]:
        try:
            vec_deleted = self.vector_store.delete_by_source(source_name)
            bm_deleted = self.bm25_index.delete_by_source(source_name)
            deleted = max(vec_deleted, bm_deleted)
            return deleted, f"删除文档 {source_name}，共 {deleted} 个文本块。"
        except Exception as e:
            return 0, f"删除文档时出错: {str(e)}"

    def list_documents(self) -> List[str]:
        return self.vector_store.get_all_sources()

    def get_stats(self) -> dict:
        return {
            "vector_count": self.vector_store.count(),
            "bm25_count": self.bm25_index.count(),
            "documents": self.list_documents(),
        }

    def search(self, query: str, top_k: Optional[int] = None):
        results = self.retriever.search(query, top_k=top_k)
        return results

    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        stream: bool = False,
    ):
        retrieved = self.search(query, top_k=top_k)
        if stream:
            return retrieved, self.generator.generate_stream(query, retrieved)
        else:
            answer = self.generator.generate(query, retrieved)
            return retrieved, answer

    def clear_all(self) -> str:
        try:
            self.vector_store.clear()
            self.bm25_index.clear()
            return "已清空所有索引数据。"
        except Exception as e:
            return f"清空数据时出错: {str(e)}"

    def save_upload(self, uploaded_file, filename: str) -> str:
        save_path = os.path.join(Config.UPLOAD_DIR, filename)
        with open(save_path, "wb") as f:
            shutil.copyfileobj(uploaded_file, f)
        return save_path
