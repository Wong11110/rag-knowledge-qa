"""
BM25 关键词检索器
不依赖向量，基于词频统计的经典信息检索算法

BM25 (Best Matching 25) 原理：
- 基于 TF-IDF 的改进版本
- TF (词频): 一个词在文档中出现越多，该文档与查询越相关
- IDF (逆文档频率): 一个词在越少的文档中出现，区分度越高
- BM25 对 TF 做了饱和处理，避免高频词过度影响得分
- 还考虑了文档长度归一化

为什么需要 BM25：
- 向量检索擅长语义匹配（"汽车" 能匹配到 "车辆"）
- BM25 擅长精确关键词匹配（搜 "Python 3.12" 不会匹配到 "Java"）
- 两者互补，混合使用效果更好
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from src.text_splitter import TextChunk
from src.logger import get_logger

logger = get_logger(__name__)


def tokenize(text: str) -> list[str]:
    """
    简单分词器

    中文按单字切分，英文按空格和标点切分
    生产环境建议使用 jieba 等专业分词库

    Args:
        text: 输入文本

    Returns:
        token 列表
    """
    # 先把英文单词提取出来
    english_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    # 中文按字切分（去掉英文和标点后的部分）
    chinese_only = re.sub(r"[a-zA-Z0-9\s\W]", "", text)
    chinese_tokens = list(chinese_only)

    return english_tokens + chinese_tokens


@dataclass
class BM25Index:
    """BM25 索引结构"""
    # 所有文档的 token 列表
    doc_tokens: list[list[str]] = field(default_factory=list)
    # 每个文档的词频 Counter
    doc_term_freqs: list[Counter] = field(default_factory=list)
    # 文档频率：每个词出现在多少个文档中
    doc_freq: Counter = field(default_factory=Counter)
    # 文档总数
    doc_count: int = 0
    # 平均文档长度
    avg_doc_len: float = 0.0
    # 原始 chunk 引用
    chunks: list[TextChunk] = field(default_factory=list)


class BM25Retriever:
    """
    BM25 检索器

    参数说明:
    - k1: 词频饱和参数，控制 TF 的增长速度（通常 1.2-2.0）
      k1 越大，高频词的权重越高
    - b: 文档长度归一化参数（0-1）
      b=0 不考虑长度，b=1 完全按长度归一化
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.index = BM25Index()

    def build_index(self, chunks: list[TextChunk]) -> None:
        """
        从文本块构建 BM25 索引

        Args:
            chunks: TextChunk 列表
        """
        self.index = BM25Index()
        self.index.chunks = chunks
        self.index.doc_count = len(chunks)

        total_len = 0
        for chunk in chunks:
            tokens = tokenize(chunk.content)
            self.index.doc_tokens.append(tokens)

            # 统计词频
            tf = Counter(tokens)
            self.index.doc_term_freqs.append(tf)

            # 更新文档频率（每个唯一词 +1）
            for token in set(tokens):
                self.index.doc_freq[token] += 1

            total_len += len(tokens)

        self.index.avg_doc_len = total_len / max(self.index.doc_count, 1)

        logger.info(
            f"BM25 索引构建完成: {self.index.doc_count} 个文档, "
            f"平均长度 {self.index.avg_doc_len:.1f} tokens"
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        BM25 检索

        Args:
            query: 查询文本
            top_k: 返回前 k 个结果

        Returns:
            结果列表，每项包含 content, metadata, score
        """
        if self.index.doc_count == 0:
            return []

        query_tokens = tokenize(query)
        scores = []

        for doc_idx in range(self.index.doc_count):
            score = self._compute_score(query_tokens, doc_idx)
            scores.append((doc_idx, score))

        # 按得分降序排列
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc_idx, score in scores[:top_k]:
            if score <= 0:
                continue
            chunk = self.index.chunks[doc_idx]
            results.append({
                "content": chunk.content,
                "metadata": chunk.metadata,
                "score": score,
            })

        return results

    def _compute_score(self, query_tokens: list[str], doc_idx: int) -> float:
        """
        计算单个文档对查询的 BM25 得分

        BM25 公式：
        score(Q, D) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

        其中：
        - f(qi, D): 查询词 qi 在文档 D 中的词频
        - |D|: 文档 D 的长度
        - avgdl: 平均文档长度
        """
        doc_len = len(self.index.doc_tokens[doc_idx])
        tf = self.index.doc_term_freqs[doc_idx]
        score = 0.0

        for token in query_tokens:
            if token not in self.index.doc_freq:
                continue

            # IDF: log((N - n + 0.5) / (n + 0.5) + 1)
            n = self.index.doc_freq[token]
            idf = math.log(
                (self.index.doc_count - n + 0.5) / (n + 0.5) + 1.0
            )

            # TF with saturation and length normalization
            freq = tf.get(token, 0)
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (
                1 - self.b + self.b * doc_len / max(self.index.avg_doc_len, 1)
            )

            score += idf * numerator / denominator

        return score
