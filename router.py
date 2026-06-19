from typing import Dict, Iterator, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOllama

from code_executor import CodeExecutor
from config import Config
from hybrid_retriever import HybridRetriever
from query_classifier import QueryClassifier
from rag_generator import RAGGenerator


class Router:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: RAGGenerator,
        classifier: Optional[QueryClassifier] = None,
        code_executor: Optional[CodeExecutor] = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.classifier = classifier or QueryClassifier()
        self.code_executor = code_executor or CodeExecutor()
        self.code_llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.CODE_GENERATOR_MODEL,
            temperature=Config.CODE_GENERATOR_TEMPERATURE,
            num_predict=1024,
        )
        self.chat_llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.LLM_MODEL,
            temperature=0.9,
            num_predict=512,
        )

    def classify(
        self,
        query: str,
        dialogue_context: str = "",
        has_documents: bool = True,
    ) -> Tuple[str, float, Dict[str, float]]:
        return self.classifier.classify(query, dialogue_context, has_documents)

    def _generate_code(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> str:
        context_data = []
        for i, (parent_doc, score, child_doc) in enumerate(retrieved_docs, 1):
            source = parent_doc.metadata.get("source", "未知来源")
            page = parent_doc.metadata.get("page", "")
            page_info = f"第{page}页" if page else "全文"
            is_table = parent_doc.metadata.get("is_table", False)
            table_tag = "[表格]" if is_table else ""
            context_data.append(
                f"文档{i} {table_tag} ({source} {page_info}):\n{parent_doc.page_content}"
            )

        context_str = "\n\n".join(context_data) if context_data else "（无检索到的文档）"

        system_prompt = """你是一个Python代码生成助手。根据用户的问题和提供的文档数据，生成可执行的Python代码来解决问题。

要求：
1. 只生成Python代码，不要生成其他解释文字
2. 数据处理和计算逻辑必须正确
3. 如果文档中有表格数据，请将数据合理定义为变量再计算
4. 使用 print() 输出最终结果
5. 代码要简洁、清晰、有注释
6. 不要使用文件操作、网络操作等不安全的代码
7. 只能使用以下库：math, statistics, numpy, pandas, datetime, collections, itertools, functools, operator, random, decimal, fractions
8. 如果需要输入数据，请将数据硬编码在代码中
9. 如果需要图表，使用 print 输出结构化结果而不是绘图
10. 确保代码可以在沙箱中安全执行"""

        context_info = f"\n\n对话历史：\n{dialogue_context}" if dialogue_context else ""
        user_prompt = f"""参考文档数据：
{context_str}{context_info}

用户问题：{query}

请生成Python代码来解决这个问题。只输出代码："""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self.code_llm.invoke(messages)
            content = response.content.strip()

            if "```python" in content:
                start = content.find("```python") + 9
                end = content.find("```", start)
                if end > start:
                    content = content[start:end].strip()
            elif "```" in content:
                start = content.find("```") + 3
                end = content.find("```", start)
                if end > start:
                    content = content[start:end].strip()

            return content.strip()
        except Exception as e:
            return f"# 代码生成失败: {str(e)}\nprint('代码生成失败')"

    def _generate_calculation_answer(
        self,
        query: str,
        code: str,
        exec_result: Dict,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
    ) -> str:
        stdout = exec_result.get("stdout", "")
        stderr = exec_result.get("stderr", "")
        success = exec_result.get("success", False)

        context_str = ""
        if retrieved_docs:
            docs_str = "\n\n".join(
                f"文档{i+1}: {parent_doc.page_content[:200]}..."
                for i, (parent_doc, _, _) in enumerate(retrieved_docs)
            )
            context_str = f"\n\n参考文档：\n{docs_str}"

        system_prompt = """你是一个数据分析助手。请根据代码执行结果，用中文回答用户的问题。

要求：
1. 用清晰、自然的中文回答
2. 解释计算过程和逻辑
3. 明确给出最终结果
4. 如果执行失败，分析失败原因并给出建议
5. 适当引用参考文档中的数据
6. 回答要条理清晰，可以使用列表和表格"""

        user_prompt = f"""用户问题：{query}

生成的代码：
```python
{code}
```

执行结果：
成功: {success}
标准输出:
{stdout if stdout else "（无）"}
错误输出:
{stderr if stderr else "（无）"}{context_str}

请用中文回答用户的问题："""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self.code_llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            return f"回答生成失败: {str(e)}\n\n执行结果: {stdout if success else stderr}"

    def _generate_chat_answer(
        self,
        query: str,
        dialogue_context: str,
    ) -> str:
        system_prompt = """你是一个友好、风趣的中文聊天助手。

要求：
1. 回答自然、亲切、有温度
2. 用中文回答
3. 如果用户问系统功能，可以简要介绍：这是一个支持文档问答、计算推理和聊天的智能助手
4. 不要回答涉及政治、敏感内容的问题
5. 回答简洁但有人情味
6. 可以适当使用表情符号"""

        context_info = f"\n\n对话历史：\n{dialogue_context}" if dialogue_context else ""
        user_prompt = f"用户说：{query}{context_info}\n\n你的回复："

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self.chat_llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            return f"抱歉，我现在无法正常聊天。错误: {str(e)}"

    def _generate_chat_stream(
        self,
        query: str,
        dialogue_context: str,
    ) -> Iterator[str]:
        system_prompt = """你是一个友好、风趣的中文聊天助手。

要求：
1. 回答自然、亲切、有温度
2. 用中文回答
3. 如果用户问系统功能，可以简要介绍：这是一个支持文档问答、计算推理和聊天的智能助手
4. 不要回答涉及政治、敏感内容的问题
5. 回答简洁但有人情味
6. 可以适当使用表情符号"""

        context_info = f"\n\n对话历史：\n{dialogue_context}" if dialogue_context else ""
        user_prompt = f"用户说：{query}{context_info}\n\n你的回复："

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        for chunk in self.chat_llm.stream(messages):
            if chunk.content:
                yield chunk.content

    def route(
        self,
        query: str,
        query_type: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
        stream: bool = False,
    ) -> Tuple[str, Optional[str], Optional[Dict], List[Tuple[Document, float, Optional[Document]]]]:
        if query_type == "fact":
            answer = self.generator.generate(query, retrieved_docs, dialogue_context)
            return answer, None, None, retrieved_docs

        elif query_type == "calculation":
            code = self._generate_code(query, retrieved_docs, dialogue_context)
            exec_result = self.code_executor.execute(code, use_subprocess=True)
            answer = self._generate_calculation_answer(
                query, code, exec_result, retrieved_docs
            )
            return answer, code, exec_result, retrieved_docs

        elif query_type == "chat":
            answer = self._generate_chat_answer(query, dialogue_context)
            return answer, None, None, []

        else:
            answer = self.generator.generate(query, retrieved_docs)
            return answer, None, None, retrieved_docs

    def route_stream(
        self,
        query: str,
        query_type: str,
        retrieved_docs: List[Tuple[Document, float, Optional[Document]]],
        dialogue_context: str = "",
    ) -> Tuple[Iterator[str], Optional[str], Optional[Dict], List[Tuple[Document, float, Optional[Document]]]]:
        if query_type == "fact":
            stream_iter = self.generator.generate_stream(query, retrieved_docs, dialogue_context)
            return stream_iter, None, None, retrieved_docs

        elif query_type == "calculation":
            code = self._generate_code(query, retrieved_docs, dialogue_context)
            exec_result = self.code_executor.execute(code, use_subprocess=True)
            answer = self._generate_calculation_answer(
                query, code, exec_result, retrieved_docs
            )

            def _answer_generator():
                yield answer

            return _answer_generator(), code, exec_result, retrieved_docs

        elif query_type == "chat":
            stream_iter = self._generate_chat_stream(query, dialogue_context)
            return stream_iter, None, None, []

        else:
            stream_iter = self.generator.generate_stream(query, retrieved_docs)
            return stream_iter, None, None, retrieved_docs
