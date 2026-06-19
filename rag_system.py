import os
import shutil
from typing import Dict, Iterator, List, Optional, Tuple

from langchain_core.documents import Document

from bm25_index import BM25Index
from code_executor import CodeExecutor
from config import Config
from dialogue_memory import DialogueMemory
from document_processor import DocumentLoader
from hybrid_retriever import HybridRetriever
from query_classifier import QueryClassifier
from rag_generator import RAGGenerator
from router import Router
from vector_store import VectorStore


class RAGSystem:
    def __init__(self):
        Config.ensure_dirs()
        self.doc_loader = DocumentLoader()
        self.vector_store = VectorStore()
        self.bm25_index = BM25Index()
        self.retriever = HybridRetriever(self.vector_store, self.bm25_index)
        self.generator = RAGGenerator()
        self.classifier = QueryClassifier()
        self.code_executor = CodeExecutor()
        self.router = Router(
            retriever=self.retriever,
            generator=self.generator,
            classifier=self.classifier,
            code_executor=self.code_executor,
        )
        self.memory: Dict[str, DialogueMemory] = {}

    def get_memory(self, session_id: Optional[str] = None) -> DialogueMemory:
        if session_id and session_id in self.memory:
            return self.memory[session_id]
        memory = DialogueMemory(session_id)
        if session_id:
            self.memory[session_id] = memory
        return memory

    def ingest_document(self, file_path: str) -> Tuple[int, str]:
        try:
            source_name = os.path.basename(file_path)
            child_docs, parent_docs = self.doc_loader.load_and_split(file_path)
            if not child_docs:
                return 0, f"文档 {source_name} 没有可提取的文本内容。"

            for chunk in child_docs:
                chunk.metadata["source"] = source_name
            for parent_id, parent_doc in parent_docs.items():
                parent_doc.metadata["source"] = source_name

            self.vector_store.add_documents(child_docs, parent_docs=parent_docs)
            self.bm25_index.add_documents(child_docs)

            table_count = sum(1 for d in parent_docs.values() if d.metadata.get("is_table", False))
            parent_count = len(parent_docs)
            msg = f"成功处理文档 {source_name}，共 {len(child_docs)} 个子块，{parent_count} 个父块"
            if table_count > 0:
                msg += f"，含 {table_count} 个表格块"
            return len(child_docs), msg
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

    def has_documents(self) -> bool:
        return self.vector_store.count() > 0

    def classify_query(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        memory = self.get_memory(session_id)
        dialogue_context = memory.get_context_window(3)
        return self.router.classify(query, dialogue_context, self.has_documents())

    def search(self, query: str, top_k: Optional[int] = None, session_id: Optional[str] = None):
        memory = self.get_memory(session_id)
        retrieval_query = memory.get_retrieval_query(query)
        results = self.retriever.search(retrieval_query, top_k=top_k)
        return results, retrieval_query

    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        stream: bool = False,
        session_id: Optional[str] = None,
    ):
        memory = self.get_memory(session_id)
        dialogue_context = memory.get_full_context()

        query_type, confidence, kw_scores = self.classify_query(query, session_id)

        retrieval_query = memory.get_retrieval_query(query)

        if query_type in ("fact", "calculation"):
            retrieved = self.retriever.search(retrieval_query, top_k=top_k)
        else:
            retrieved = []

        if stream:
            answer_iter, code, exec_result, final_retrieved = self.router.route_stream(
                query=query,
                query_type=query_type,
                retrieved_docs=retrieved,
                dialogue_context=dialogue_context,
            )

            def _stream_with_memory():
                full_answer = ""
                for chunk in answer_iter:
                    full_answer += chunk
                    yield chunk
                memory.add_message(
                    "user",
                    query,
                    metadata={
                        "query_type": query_type,
                        "confidence": confidence,
                        "retrieval_query": retrieval_query,
                    },
                )
                memory.add_message(
                    "assistant",
                    full_answer,
                    metadata={
                        "query_type": query_type,
                        "code_generated": bool(code),
                        "exec_success": exec_result.get("success") if exec_result else None,
                    },
                )

            return (
                final_retrieved,
                _stream_with_memory(),
                query_type,
                confidence,
                retrieval_query,
                code,
                exec_result,
            )
        else:
            answer, code, exec_result, final_retrieved = self.router.route(
                query=query,
                query_type=query_type,
                retrieved_docs=retrieved,
                dialogue_context=dialogue_context,
                stream=False,
            )

            memory.add_message(
                "user",
                query,
                metadata={
                    "query_type": query_type,
                    "confidence": confidence,
                    "retrieval_query": retrieval_query,
                },
            )
            memory.add_message(
                "assistant",
                answer,
                metadata={
                    "query_type": query_type,
                    "code_generated": bool(code),
                    "exec_success": exec_result.get("success") if exec_result else None,
                },
            )

            return (
                final_retrieved,
                answer,
                query_type,
                confidence,
                retrieval_query,
                code,
                exec_result,
            )

    def clear_chat_history(self, session_id: Optional[str] = None) -> str:
        if session_id and session_id in self.memory:
            self.memory[session_id].clear()
            del self.memory[session_id]
            return "对话历史已清空。"
        elif not session_id:
            self.memory.clear()
            return "所有对话历史已清空。"
        return "未找到指定会话。"

    def get_chat_stats(self, session_id: Optional[str] = None) -> Dict:
        if session_id and session_id in self.memory:
            return self.memory[session_id].get_stats()
        return {}

    def clear_all(self) -> str:
        try:
            self.vector_store.clear()
            self.bm25_index.clear()
            self.memory.clear()
            return "已清空所有索引数据和对话历史。"
        except Exception as e:
            return f"清空数据时出错: {str(e)}"

    def save_upload(self, uploaded_file, filename: str) -> str:
        save_path = os.path.join(Config.UPLOAD_DIR, filename)
        with open(save_path, "wb") as f:
            shutil.copyfileobj(uploaded_file, f)
        return save_path
