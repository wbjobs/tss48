import os
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Config


class DocumentLoader:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )

    def load_file(self, file_path: str) -> List[Document]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self._load_pdf(file_path)
        elif ext in (".docx", ".doc"):
            return self._load_docx(file_path)
        elif ext == ".txt":
            return self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def _load_pdf(self, file_path: str) -> List[Document]:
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
                            "source": os.path.basename(file_path),
                            "page": page.metadata.get("page", 0) + 1,
                            "type": "pdf",
                        },
                    )
                )
        return docs

    def _load_docx(self, file_path: str) -> List[Document]:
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
                            "source": os.path.basename(file_path),
                            "page": 1,
                            "type": "docx",
                        },
                    )
                )
        return docs

    def _load_txt(self, file_path: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if not content.strip():
            return []
        return [
            Document(
                page_content=content,
                metadata={
                    "source": os.path.basename(file_path),
                    "page": 1,
                    "type": "txt",
                },
            )
        ]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        return self.text_splitter.split_documents(documents)

    def load_and_split(self, file_path: str) -> List[Document]:
        docs = self.load_file(file_path)
        return self.split_documents(docs)
