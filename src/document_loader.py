"""
文档加载器
支持 PDF、TXT、Markdown、DOCX 格式的文档读取
"""
import os
from pathlib import Path
from dataclasses import dataclass

from config.settings import settings


@dataclass
class Document:
    """文档数据结构"""
    content: str          # 文档文本内容
    metadata: dict        # 元数据（文件名、页码等）

    def __repr__(self) -> str:
        preview = self.content[:80] + "..." if len(self.content) > 80 else self.content
        return f"Document(source={self.metadata.get('source', '?')}, len={len(self.content)}, preview='{preview}')"


class DocumentLoader:
    """
    统一的文档加载器
    根据文件扩展名自动选择对应的解析方式
    """

    def load(self, file_path: str) -> list[Document]:
        """
        加载单个文件，返回 Document 列表

        Args:
            file_path: 文件路径

        Returns:
            Document 列表（PDF 可能返回多个，每页一个）
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()
        if ext not in settings.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式: {ext}，"
                f"支持的格式: {settings.SUPPORTED_EXTENSIONS}"
            )

        loader_map = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_text,
            ".docx": self._load_docx,
        }

        loader_fn = loader_map[ext]
        return loader_fn(file_path)

    def load_directory(self, dir_path: str) -> list[Document]:
        """
        加载目录下所有支持格式的文件

        Args:
            dir_path: 目录路径

        Returns:
            所有文件解析后的 Document 列表
        """
        documents = []
        dir_p = Path(dir_path)

        for ext in settings.SUPPORTED_EXTENSIONS:
            for file_path in dir_p.glob(f"**/*{ext}"):
                try:
                    docs = self.load(str(file_path))
                    documents.extend(docs)
                except Exception as e:
                    print(f"[WARN] 加载文件失败 {file_path}: {e}")

        return documents

    def _load_pdf(self, file_path: str) -> list[Document]:
        """解析 PDF 文件，每页生成一个 Document"""
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        documents = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:  # 跳过空页
                documents.append(Document(
                    content=text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "page": i + 1,
                        "total_pages": len(reader.pages),
                    }
                ))

        return documents

    def _load_text(self, file_path: str) -> list[Document]:
        """解析纯文本 / Markdown 文件"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            return []

        return [Document(
            content=content,
            metadata={"source": os.path.basename(file_path)}
        )]

    def _load_docx(self, file_path: str) -> list[Document]:
        """解析 Word 文档"""
        from docx import Document as DocxDocument

        doc = DocxDocument(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        content = "\n".join(paragraphs)

        if not content:
            return []

        return [Document(
            content=content,
            metadata={"source": os.path.basename(file_path)}
        )]
