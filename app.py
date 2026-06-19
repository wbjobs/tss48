import os
import time
from typing import List, Tuple

import gradio as gr
from langchain_core.documents import Document

from config import Config
from rag_system import RAGSystem


rag_sys = None


def get_rag_system() -> RAGSystem:
    global rag_sys
    if rag_sys is None:
        rag_sys = RAGSystem()
    return rag_sys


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


def answer_question(question: str, top_k: int, stream: bool):
    if not question.strip():
        return "", "请输入您的问题。"

    rag = get_rag_system()

    if stream:
        retrieved, answer_iter = rag.query(question, top_k=top_k, stream=True)
        sources_text = ""
        if retrieved:
            parts = []
            for i, (parent_doc, score, child_doc) in enumerate(retrieved, 1):
                parts.append(format_source_info(parent_doc, score, i, child_doc))
            sources_text = "\n".join(parts)
        else:
            sources_text = "未检索到相关文档。"

        partial_answer = ""
        for chunk in answer_iter:
            partial_answer += chunk
            yield partial_answer, sources_text
        return
    else:
        retrieved, answer = rag.query(question, top_k=top_k, stream=False)
        sources_text = ""
        if retrieved:
            parts = []
            for i, (parent_doc, score, child_doc) in enumerate(retrieved, 1):
                parts.append(format_source_info(parent_doc, score, i, child_doc))
            sources_text = "\n".join(parts)
        else:
            sources_text = "未检索到相关文档。"
        yield answer, sources_text


def create_ui():
    Config.ensure_dirs()

    with gr.Blocks(
        title="混合检索 RAG 问答系统",
        theme=gr.themes.Soft(),
        css="""
        .container { max-width: 1400px; margin: 0 auto; }
        .answer-box { min-height: 300px; }
        .sources-box { min-height: 400px; }
        """,
    ) as demo:
        gr.Markdown(
            """
            # 🔍 混合检索 RAG 问答系统
            **基于 LangChain + ChromaDB + Ollama + BM25 + BGE Reranker**

            功能特性：支持 PDF/Word/TXT 文档上传，向量检索 + 关键词检索 + 智能重排序，本地大模型生成回答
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

                clear_btn = gr.Button("⚠️ 清空所有数据", variant="stop")

            with gr.Column(scale=2, elem_classes="container"):
                gr.Markdown("## 💬 智能问答")

                question_input = gr.Textbox(
                    label="请输入您的问题",
                    placeholder="例如：请介绍一下文档的主要内容？",
                    lines=2,
                )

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

                ask_btn = gr.Button("🚀 生成回答", variant="primary", size="lg")

                answer_output = gr.Markdown(
                    label="🤖 回答",
                    elem_classes="answer-box",
                )
                sources_output = gr.Markdown(
                    label="📚 参考来源（含文档片段引用）",
                    elem_classes="sources-box",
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
        clear_btn.click(
            clear_all_handler,
            outputs=[upload_output, doc_list],
        )
        ask_btn.click(
            answer_question,
            inputs=[question_input, top_k_slider, stream_checkbox],
            outputs=[answer_output, sources_output],
        )
        question_input.submit(
            answer_question,
            inputs=[question_input, top_k_slider, stream_checkbox],
            outputs=[answer_output, sources_output],
        )

    return demo


def main():
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
