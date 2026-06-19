import os
import uuid
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Config


class DocumentLoader:
    def __init__(self):
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.PARENT_CHUNK_SIZE,
            chunk_overlap=Config.PARENT_CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )

    def load_and_split(
        self, file_path: str
    ) -> Tuple[List[Document], Dict[str, Document]]:
        raw_docs = self._load_file(file_path)
        if not raw_docs:
            return [], {}

        table_blocks, text_blocks = self._extract_tables(file_path, raw_docs)

        parent_docs: Dict[str, Document] = {}
        child_docs: List[Document] = []

        for table_doc in table_blocks:
            parent_id = str(uuid.uuid4())
            table_doc.metadata["parent_id"] = parent_id
            table_doc.metadata["is_table"] = True
            parent_docs[parent_id] = table_doc

            table_child_id = str(uuid.uuid4())
            child_doc = Document(
                page_content=table_doc.page_content,
                metadata={
                    **table_doc.metadata,
                    "parent_id": parent_id,
                    "child_id": table_child_id,
                    "is_table": True,
                },
            )
            child_docs.append(child_doc)

        for text_doc in text_blocks:
            parent_chunks = self.parent_splitter.split_documents([text_doc])
            for parent_chunk in parent_chunks:
                parent_id = str(uuid.uuid4())
                parent_chunk.metadata["parent_id"] = parent_id
                parent_chunk.metadata["is_table"] = False
                parent_docs[parent_id] = parent_chunk

                child_chunks = self.child_splitter.split_documents([parent_chunk])
                for child_chunk in child_chunks:
                    child_id = str(uuid.uuid4())
                    child_chunk.metadata["parent_id"] = parent_id
                    child_chunk.metadata["child_id"] = child_id
                    child_chunk.metadata["is_table"] = False
                    child_docs.append(child_chunk)

        return child_docs, parent_docs

    def _load_file(self, file_path: str) -> List[Document]:
        ext = os.path.splitext(file_path)[1].lower()
        source = os.path.basename(file_path)
        if ext == ".pdf":
            return self._load_pdf(file_path, source)
        elif ext in (".docx", ".doc"):
            return self._load_docx(file_path, source)
        elif ext == ".txt":
            return self._load_txt(file_path, source)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def _load_pdf(self, file_path: str, source: str) -> List[Document]:
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(file_path)
        pages = loader.load()
        docs = []
        for page in pages:
            if page.page_content.strip():
                docs.append(
                    Document(
                        page_content=page.page_content,
                        metadata={
                            "source": source,
                            "page": page.metadata.get("page", 0) + 1,
                            "type": "pdf",
                        },
                    )
                )
        return docs

    def _load_docx(self, file_path: str, source: str) -> List[Document]:
        from langchain_community.document_loaders import Docx2txtLoader

        loader = Docx2txtLoader(file_path)
        data = loader.load()
        docs = []
        for doc in data:
            if doc.page_content.strip():
                docs.append(
                    Document(
                        page_content=doc.page_content,
                        metadata={
                            "source": source,
                            "page": 1,
                            "type": "docx",
                        },
                    )
                )
        return docs

    def _load_txt(self, file_path: str, source: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if not content.strip():
            return []
        return [
            Document(
                page_content=content,
                metadata={
                    "source": source,
                    "page": 1,
                    "type": "txt",
                },
            )
        ]

    def _extract_tables(
        self,
        file_path: str,
        raw_docs: List[Document],
    ) -> Tuple[List[Document], List[Document]]:
        table_blocks: List[Document] = []
        text_blocks: List[Document] = []
        ext = os.path.splitext(file_path)[1].lower()
        source = os.path.basename(file_path)

        if ext == ".pdf":
            table_blocks, text_blocks = self._extract_tables_pdf(file_path, source)
        elif ext in (".docx", ".doc"):
            table_blocks, text_blocks = self._extract_tables_docx(file_path, source)
        else:
            text_blocks = list(raw_docs)
            return table_blocks, text_blocks

        if not table_blocks:
            text_blocks = list(raw_docs)
            return table_blocks, text_blocks

        existing_text = "\n".join(t.page_content for t in raw_docs)
        filtered_text_blocks = []
        for tb in text_blocks:
            tb_content = tb.page_content.strip()
            if tb_content and tb_content not in existing_text:
                is_table_substring = False
                for table_doc in table_blocks:
                    if tb_content in table_doc.page_content:
                        is_table_substring = True
                        break
                if not is_table_substring:
                    filtered_text_blocks.append(tb)

        if not filtered_text_blocks:
            filtered_text_blocks = [
                doc for doc in raw_docs
                if doc.page_content.strip()
                and not any(
                    doc.page_content.strip() in t.page_content
                    for t in table_blocks
                )
            ]

        return table_blocks, filtered_text_blocks

    def _extract_tables_pdf(
        self, file_path: str, source: str
    ) -> Tuple[List[Document], List[Document]]:
        table_blocks: List[Document] = []
        text_blocks: List[Document] = []

        try:
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(
                filename=file_path,
                strategy="hi_res",
                infer_table_structure=True,
            )
            page_num = 1
            for element in elements:
                el_type = type(element).__name__
                page_number = getattr(element.metadata, "page_number", None) or page_num
                if el_type == "Table":
                    md_text = self._table_element_to_markdown(element)
                    if md_text.strip():
                        table_blocks.append(
                            Document(
                                page_content=md_text,
                                metadata={
                                    "source": source,
                                    "page": page_number,
                                    "type": "pdf",
                                    "is_table": True,
                                    "table_index": len(table_blocks) + 1,
                                },
                            )
                        )
                elif el_type in ("NarrativeText", "Text", "Title", "ListItem", "Header", "Footer"):
                    text_content = str(element).strip()
                    if text_content:
                        text_blocks.append(
                            Document(
                                page_content=text_content,
                                metadata={
                                    "source": source,
                                    "page": page_number,
                                    "type": "pdf",
                                },
                            )
                        )
        except ImportError:
            try:
                from unstructured.partition.auto import partition

                elements = partition(
                    filename=file_path,
                    strategy="fast",
                    infer_table_structure=True,
                )
                for element in elements:
                    el_type = type(element).__name__
                    if el_type == "Table":
                        md_text = self._table_element_to_markdown(element)
                        if md_text.strip():
                            table_blocks.append(
                                Document(
                                    page_content=md_text,
                                    metadata={
                                        "source": source,
                                        "page": 1,
                                        "type": "pdf",
                                        "is_table": True,
                                        "table_index": len(table_blocks) + 1,
                                    },
                                )
                            )
            except Exception:
                pass
        except Exception:
            pass

        return table_blocks, text_blocks

    def _extract_tables_docx(
        self, file_path: str, source: str
    ) -> Tuple[List[Document], List[Document]]:
        table_blocks: List[Document] = []
        text_blocks: List[Document] = []

        try:
            from unstructured.partition.docx import partition_docx

            elements = partition_docx(
                filename=file_path,
                infer_table_structure=True,
            )
            for element in elements:
                el_type = type(element).__name__
                if el_type == "Table":
                    md_text = self._table_element_to_markdown(element)
                    if md_text.strip():
                        table_blocks.append(
                            Document(
                                page_content=md_text,
                                metadata={
                                    "source": source,
                                    "page": 1,
                                    "type": "docx",
                                    "is_table": True,
                                    "table_index": len(table_blocks) + 1,
                                },
                            )
                        )
                elif el_type in ("NarrativeText", "Text", "Title", "ListItem", "Header", "Footer"):
                    text_content = str(element).strip()
                    if text_content:
                        text_blocks.append(
                            Document(
                                page_content=text_content,
                                metadata={
                                    "source": source,
                                    "page": 1,
                                    "type": "docx",
                                },
                            )
                        )
        except ImportError:
            try:
                from unstructured.partition.auto import partition

                elements = partition(
                    filename=file_path,
                    infer_table_structure=True,
                )
                for element in elements:
                    el_type = type(element).__name__
                    if el_type == "Table":
                        md_text = self._table_element_to_markdown(element)
                        if md_text.strip():
                            table_blocks.append(
                                Document(
                                    page_content=md_text,
                                    metadata={
                                        "source": source,
                                        "page": 1,
                                        "type": "docx",
                                        "is_table": True,
                                        "table_index": len(table_blocks) + 1,
                                    },
                                )
                            )
            except Exception:
                pass
        except Exception:
            pass

        if not table_blocks:
            table_blocks = self._extract_docx_tables_fallback(file_path, source)

        return table_blocks, text_blocks

    def _extract_docx_tables_fallback(
        self, file_path: str, source: str
    ) -> List[Document]:
        table_blocks: List[Document] = []
        try:
            from docx import Document as DocxDocument

            doc = DocxDocument(file_path)
            for idx, table in enumerate(doc.tables):
                md_lines = []
                for row_idx, row in enumerate(table.rows):
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    md_lines.append("| " + " | ".join(cells) + " |")
                    if row_idx == 0:
                        md_lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
                if md_lines:
                    table_num = idx + 1
                    header = f"**表格 {table_num}**\n\n"
                    table_blocks.append(
                        Document(
                            page_content=header + "\n".join(md_lines),
                            metadata={
                                "source": source,
                                "page": 1,
                                "type": "docx",
                                "is_table": True,
                                "table_index": table_num,
                            },
                        )
                    )
        except Exception:
            pass
        return table_blocks

    def _table_element_to_markdown(self, element) -> str:
        html_text = ""
        if hasattr(element.metadata, "text_as_html") and element.metadata.text_as_html:
            html_text = element.metadata.text_as_html
        elif hasattr(element, "metadata") and hasattr(element.metadata, "text_as_html"):
            html_text = element.metadata.text_as_html

        if html_text:
            md = self._html_table_to_markdown(html_text)
            if md.strip():
                return md

        raw_text = str(element).strip()
        if raw_text:
            return raw_text

        return ""

    def _html_table_to_markdown(self, html: str) -> str:
        try:
            import re

            rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
            if not rows:
                return ""

            md_lines: List[str] = []
            for row_idx, row_html in enumerate(rows):
                cells = re.findall(
                    r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.DOTALL | re.IGNORECASE
                )
                cleaned = []
                for cell in cells:
                    cell_text = re.sub(r"<[^>]+>", "", cell).strip()
                    cell_text = cell_text.replace("\n", " ").replace("|", "\\|")
                    cleaned.append(cell_text)
                if cleaned:
                    md_lines.append("| " + " | ".join(cleaned) + " |")
                    if row_idx == 0:
                        md_lines.append(
                            "| " + " | ".join(["---"] * len(cleaned)) + " |"
                        )

            return "\n".join(md_lines)
        except Exception:
            return ""
