import os
import time
import uuid
from typing import Dict, List, Optional, Tuple

import gradio as gr
from langchain_core.documents import Document

from config import Config
from rag_system import RAGSystem


rag_sys = None
DEFAULT_SESSION_ID = "default_session"


def get_rag_system() -> RAGSystem:
    global rag_sys
    if rag_sys is None:
        rag_sys = RAGSystem()
    return rag_sys


def get_session_id(session_state: Optional[Dict] = None) -> str:
    if session_state and "session_id" in session_state:
        return session_state["session_id"]
    return DEFAULT_SESSION_ID


def format_source_info(
    parent_doc: Document, score: float, idx: int, child_doc: Document = None
) -> str:
    source = parent_doc.metadata.get("source", "未知来源")
    page = parent_doc.metadata.get("page", "")
    page_info = f" - 第{page}页" if page else ""
    is_table = parent_doc.metadata.get("is_table", False)
    table_tag = "📊 " if is_table else "📄 "
    content_preview = parent_doc.page_content[:300]
    if len(parent_doc.page_content) > 300:
        content_preview += "..."

    child_info = ""
    if child_doc:
        child_preview = child_doc.page_content[:150]
        if len(child_doc.page_content) > 150:
            child_preview += "..."
        child_info = f"\n> 🎯 匹配片段: {child_preview}"

    return f"""### {table_tag}参考文档 {idx}
**来源**: {source}{page_info} | **相关度**: {score:.4f}{(" | **表格数据**" if is_table else "")}

```
{content_preview}
```
{child_info}
---"""


def format_query_info(
    query_type: str,
    confidence: float,
    retrieval_query: Optional[str] = None,
    original_query: str = "",
) -> str:
    type_emoji = {
        "fact": "🔍 事实查询",
        "calculation": "🧮 计算推理",
        "chat": "💬 闲聊对话",
    }.get(query_type, "❓ 未知类型")

    type_name = Config.QUERY_TYPES.get(query_type, "未知类型")

    info = f"**{type_emoji}** | **置信度**: {confidence:.2%}"

    if retrieval_query and retrieval_query != original_query:
        info += f"\n\n🔄 **检索查询**: `{retrieval_query}`"

    return info


def format_code_block(code: str, exec_result: Optional[Dict] = None) -> str:
    if not code:
        return ""

    parts = [
        "### 💻 生成的代码",
        "```python",
        code,
        "```",
    ]

    if exec_result:
        parts.append("\n### ⚡ 执行结果")
        if exec_result.get("success"):
            parts.append("✅ **执行成功**")
            if exec_result.get("stdout"):
                parts.append("```")
                parts.append(exec_result["stdout"])
                parts.append("```")
        else:
            parts.append("❌ **执行失败**")
            if exec_result.get("stderr"):
                parts.append("```")
                parts.append(exec_result["stderr"])
                parts.append("```")

    return "\n".join(parts)


def handle_upload(files):
    if not files:
        return "请先选择要上传的文件。", get_document_list()
    results = []
    rag = get_rag_system()
    for file_obj in files:
        try:
            file_path = file_obj if isinstance(file_obj, str) else file_obj.name
            count, msg = rag.ingest_document(file_path)
            results.append(msg)
        except Exception as e:
            results.append(f"处理文件时出错: {str(e)}")
    return "\n".join(results), get_document_list()


def get_document_list() -> str:
    try:
        rag = get_rag_system()
        docs = rag.list_documents()
        stats = rag.get_stats()
        if not docs:
            return "📭 知识库为空，请先上传文档。"
        lines = [f"📚 **知识库概览** (共 {stats['vector_count']} 个文本块)"]
        for i, d in enumerate(docs, 1):
            lines.append(f"  {i}. 📄 {d}")
        return "\n".join(lines)
    except Exception as e:
        return f"获取文档列表时出错: {str(e)}"


def delete_document_handler(source_name: str):
    if not source_name:
        return "请输入要删除的文档名称。", get_document_list()
    rag = get_rag_system()
    count, msg = rag.delete_document(source_name.strip())
    return msg, get_document_list()


def clear_all_handler():
    rag = get_rag_system()
    msg = rag.clear_all()
    return msg, get_document_list()


def clear_chat_handler(history: List):
    rag = get_rag_system()
    msg = rag.clear_chat_history(DEFAULT_SESSION_ID)
    return [], "", msg


def user_input_handler(user_message: str, history: List):
    if not user_message.strip():
        return "", history, "", "", ""
    history = history or []
    history.append([user_message, None])
    return "", history, "", "", ""


def bot_response_handler(
    history: List,
    top_k: int,
    stream: bool,
    session_state: Optional[Dict] = None,
):
    if not history or not history[-1] or history[-1][0] is None:
        yield history, "", "", ""
        return

    user_message = history[-1][0]
    history[-1][1] = ""

    rag = get_rag_system()
    session_id = get_session_id(session_state)

    (
        retrieved,
        answer_iter,
        query_type,
        confidence,
        retrieval_query,
        code,
        exec_result,
    ) = rag.query(
        query=user_message,
        top_k=top_k,
        stream=stream,
        session_id=session_id,
    )

    query_info = format_query_info(query_type, confidence, retrieval_query, user_message)

    sources_text = ""
    if retrieved:
        parts = []
        for i, (parent_doc, score, child_doc) in enumerate(retrieved, 1):
            parts.append(format_source_info(parent_doc, score, i, child_doc))
        sources_text = "\n".join(parts)
    elif query_type != "chat":
        sources_text = "未检索到相关文档。"

    code_text = format_code_block(code, exec_result) if code else ""

    if stream:
        for chunk in answer_iter:
            if chunk:
                history[-1][1] += chunk
                yield history, query_info, sources_text, code_text
    else:
        history[-1][1] = answer_iter
        yield history, query_info, sources_text, code_text


def create_ui():
    Config.ensure_dirs()

    with gr.Blocks(
        title="混合检索 RAG 问答系统",
        theme=gr.themes.Soft(),
        css="""
        .container { max-width: 1400px; margin: 0 auto; }
        .chat-container { height: 600px; }
        .sources-box { min-height: 400px; }
        .code-box { max-height: 400px; overflow-y: auto; }
        """,
    ) as demo:
        session_state = gr.State({"session_id": DEFAULT_SESSION_ID})

        gr.Markdown(
            """
            # 🔍 智能 RAG 问答系统
            **基于 LangChain + ChromaDB + Ollama + 混合检索 + 智能路由 + 多轮对话**

            支持：📄 文档问答 | 🧮 计算推理 | 💬 闲聊对话 | 📊 表格提取 | 🧠 对话记忆
            """
        )

        with gr.Row():
            with gr.Column(scale=1, elem_classes="container"):
                gr.Markdown("## 📁 文档管理")

                upload_input = gr.File(
                    label="上传文档",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".doc", ".txt"],
                )
                upload_btn = gr.Button("📤 上传并索引", variant="primary")
                upload_output = gr.Textbox(label="处理结果", lines=3, interactive=False)

                gr.Markdown("---")
                doc_list = gr.Markdown(label="📚 当前文档列表", value=get_document_list())

                with gr.Row():
                    refresh_btn = gr.Button("🔄 刷新列表")
                    delete_input = gr.Textbox(label="要删除的文档名", placeholder="输入完整文件名")
                    delete_btn = gr.Button("🗑️ 删除文档", variant="stop")

                with gr.Row():
                    clear_data_btn = gr.Button("⚠️ 清空所有数据", variant="stop")
                    clear_chat_btn = gr.Button("🔄 清空对话", variant="secondary")

            with gr.Column(scale=2, elem_classes="container"):
                gr.Markdown("## 💬 智能对话")

                with gr.Row():
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="返回参考文档数量",
                    )
                    stream_checkbox = gr.Checkbox(
                        label="流式输出",
                        value=True,
                    )

                chatbot = gr.Chatbot(
                    label="对话",
                    height=500,
                    elem_classes="chat-container",
                    bubble_full_width=False,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="请输入您的问题",
                        placeholder="例如：请计算一下销售额的增长率...",
                        scale=4,
                    )
                    submit_btn = gr.Button("🚀 发送", variant="primary", scale=1, size="lg")

                query_info_output = gr.Markdown(label="🔍 查询分析")

                with gr.Tab("📚 参考来源"):
                    sources_output = gr.Markdown(
                        label="参考来源（含文档片段引用）",
                        elem_classes="sources-box",
                    )

                with gr.Tab("💻 代码执行"):
                    code_output = gr.Markdown(
                        label="生成的代码与执行结果",
                        elem_classes="code-box",
                    )

        upload_btn.click(
            handle_upload,
            inputs=[upload_input],
            outputs=[upload_output, doc_list],
        )
        refresh_btn.click(
            lambda: get_document_list(),
            outputs=[doc_list],
        )
        delete_btn.click(
            delete_document_handler,
            inputs=[delete_input],
            outputs=[upload_output, doc_list],
        )
        clear_data_btn.click(
            clear_all_handler,
            outputs=[upload_output, doc_list],
        )
        clear_chat_btn.click(
            clear_chat_handler,
            inputs=[chatbot],
            outputs=[chatbot, msg_input, upload_output],
        )

        msg_input.submit(
            user_input_handler,
            inputs=[msg_input, chatbot],
            outputs=[msg_input, chatbot, query_info_output, sources_output, code_output],
            queue=False,
        ).then(
            bot_response_handler,
            inputs=[chatbot, top_k_slider, stream_checkbox, session_state],
            outputs=[chatbot, query_info_output, sources_output, code_output],
        )

        submit_btn.click(
            user_input_handler,
            inputs=[msg_input, chatbot],
            outputs=[msg_input, chatbot, query_info_output, sources_output, code_output],
            queue=False,
        ).then(
            bot_response_handler,
            inputs=[chatbot, top_k_slider, stream_checkbox, session_state],
            outputs=[chatbot, query_info_output, sources_output, code_output],
        )

    return demo


def main():
    demo = create_ui()
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
