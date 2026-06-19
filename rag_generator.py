from typing import Iterator, List, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOllama

from config import Config


class RAGGenerator:
    def __init__(self):
        self.llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            num_predict=Config.LLM_MAX_TOKENS,
        )

    def _build_context(self, retrieved_docs: List[Tuple[Document, float]]) -> str:
        context_parts = []
        for i, (doc, score) in enumerate(retrieved_docs, 1):
            source = doc.metadata.get("source", "未知来源")
            page = doc.metadata.get("page", "")
            page_info = f"，第{page}页" if page else ""
            context_parts.append(
                f"【参考文档{i}】来源: {source}{page_info}，相关度: {score:.4f}\n{doc.page_content}"
            )
        return "\n\n".join(context_parts)

    def _build_prompt(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> List:
        system_prompt = """你是一个专业的文档问答助手。请根据用户提供的参考文档，用中文回答用户的问题。
要求：
1. 基于参考文档中的事实回答，不要编造信息
2. 如果参考文档中没有相关信息，请明确说明"根据参考文档无法回答此问题"
3. 回答应条理清晰，引用关键信息
4. 适当引用参考文档来源"""

        context = self._build_context(retrieved_docs)
        user_prompt = f"参考文档：\n{context}\n\n用户问题：{query}\n\n请回答："

        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

    def generate(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> str:
        if not retrieved_docs:
            return "未检索到相关文档，请先上传文档或调整查询。"

        messages = self._build_prompt(query, retrieved_docs)
        response = self.llm.invoke(messages)
        return response.content

    def generate_stream(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> Iterator[str]:
        if not retrieved_docs:
            yield "未检索到相关文档，请先上传文档或调整查询。"
            return

        messages = self._build_prompt(query, retrieved_docs)
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content
