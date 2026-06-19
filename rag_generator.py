from typing import Iterator, List, Optional, Tuple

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

    def _build_context(
        self,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> str:
        parts = []
        if dialogue_context:
            parts.append(f"【对话历史】\n{dialogue_context}")

        for i, (parent_doc, score, child_doc) in enumerate(retrieved_docs, 1):
            source = parent_doc.metadata.get("source", "未知来源")
            page = parent_doc.metadata.get("page", "")
            page_info = f"，第{page}页" if page else ""
            is_table = parent_doc.metadata.get("is_table", False)
            table_info = "【表格数据】" if is_table else ""

            child_preview = ""
            if child_doc:
                child_text = child_doc.page_content[:150]
                if len(child_doc.page_content) > 150:
                    child_text += "..."
                child_preview = f"\n> 匹配片段: {child_text}"

            parts.append(
                f"【参考文档{i}】{table_info}来源: {source}{page_info}，相关度: {score:.4f}\n{parent_doc.page_content}{child_preview}"
            )
        return "\n\n".join(parts)

    def _build_prompt(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> List:
        system_prompt = """你是一个专业的文档问答助手。请根据用户提供的参考文档和对话历史，用中文回答用户的问题。
要求：
1. 基于参考文档中的事实回答，不要编造信息
2. 如果参考文档中没有相关信息，请明确说明"根据参考文档无法回答此问题"
3. 回答应条理清晰，引用关键信息
4. 适当引用参考文档来源
5. 参考文档中包含表格数据时，请准确解读表格内容，保留数值和结构的准确性
6. 每段参考文档提供了完整的上下文段落（父文档），以及匹配到的关键片段，请结合完整上下文理解
7. 结合对话历史理解用户的指代和意图，如果有指代消解需要，结合上下文处理"""

        context = self._build_context(retrieved_docs, dialogue_context)
        user_prompt = f"参考信息：\n{context}\n\n用户问题：{query}\n\n请回答："

        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

    def generate(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> str:
        if not retrieved_docs:
            return "未检索到相关文档，请先上传文档或调整查询。"

        messages = self._build_prompt(query, retrieved_docs, dialogue_context)
        response = self.llm.invoke(messages)
        return response.content

    def generate_stream(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> Iterator[str]:
        if not retrieved_docs:
            yield "未检索到相关文档，请先上传文档或调整查询。"
            return

        messages = self._build_prompt(query, retrieved_docs, dialogue_context)
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content
