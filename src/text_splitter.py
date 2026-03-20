"""
文本分割器
将长文档切分为适合向量化的小块（chunks）

为什么需要分割：
1. Embedding 模型有 token 限制
2. 小块文本检索更精确
3. 送给 LLM 的上下文更聚焦
"""
from dataclasses import dataclass

from src.document_loader import Document
from config.settings import settings


@dataclass
class TextChunk:
    """文本块数据结构"""
    content: str        # 块文本内容
    metadata: dict      # 继承自原始文档的元数据 + chunk_index


class TextSplitter:
    """
    基于字符的文本分割器（带重叠）

    核心参数：
    - chunk_size: 每个块的最大字符数
    - chunk_overlap: 相邻块之间的重叠字符数（保持上下文连贯）
    """

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # 按优先级排列的分隔符：段落 > 句子 > 逗号 > 空格
        self.separators = separators or ["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";", " "]

    def split_documents(self, documents: list[Document]) -> list[TextChunk]:
        """
        将多个 Document 分割为 TextChunk 列表

        Args:
            documents: Document 列表

        Returns:
            TextChunk 列表
        """
        all_chunks = []
        for doc in documents:
            chunks = self._split_text(doc.content)
            for i, chunk_text in enumerate(chunks):
                all_chunks.append(TextChunk(
                    content=chunk_text,
                    metadata={**doc.metadata, "chunk_index": i}
                ))
        return all_chunks

    def _split_text(self, text: str) -> list[str]:
        """
        递归分割文本

        策略：尝试用最优先的分隔符切分，如果切分后某块仍然
        超过 chunk_size，则用下一个分隔符继续切分
        """
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # 找到能成功切分的分隔符
        for sep in self.separators:
            if sep in text:
                splits = text.split(sep)
                return self._merge_splits(splits, sep)

        # 所有分隔符都不行，强制按长度切分
        return self._force_split(text)

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """
        将切分后的片段合并为不超过 chunk_size 的块
        相邻块之间保留 chunk_overlap 的重叠
        """
        chunks = []
        current_chunk: list[str] = []
        current_length = 0

        for piece in splits:
            piece = piece.strip()
            if not piece:
                continue

            piece_len = len(piece)

            # 如果加入当前块会超出限制，先保存当前块
            if current_length + piece_len + len(separator) > self.chunk_size and current_chunk:
                chunk_text = separator.join(current_chunk).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # 保留尾部片段实现重叠
                overlap_chunks = []
                overlap_len = 0
                for prev_piece in reversed(current_chunk):
                    if overlap_len + len(prev_piece) > self.chunk_overlap:
                        break
                    overlap_chunks.insert(0, prev_piece)
                    overlap_len += len(prev_piece)

                current_chunk = overlap_chunks
                current_length = overlap_len

            current_chunk.append(piece)
            current_length += piece_len

        # 处理最后一个块
        if current_chunk:
            chunk_text = separator.join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    def _force_split(self, text: str) -> list[str]:
        """强制按字符长度切分（最后手段）"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap  # 带重叠地移动窗口
        return chunks
