"""
混合检索器
融合向量检索（语义匹配）和 BM25 检索（关键词匹配）

核心思路 — Reciprocal Rank Fusion (RRF):
两种检索策略各有优劣，通过 RRF 算法将两个排序列表融合为一个，
综合考虑每个文档在两个列表中的排名位置。

为什么不直接加权分数：
- 向量检索返回的是余弦距离（0-2），BM25 返回的是 TF-IDF 分数（无上界）
- 两种分数量纲完全不同，直接加权没有意义
- RRF 只看排名不看分数，天然解决了量纲问题
"""
from src.vector_store import VectorStore
from src.bm25_retriever import BM25Retriever
from src.text_splitter import TextChunk
from src.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class HybridRetriever:
    """
    混合检索器

    结合向量检索和 BM25 检索，使用 RRF 算法融合结果

    参数:
        vector_weight: 向量检索结果的权重 (0-1)
        rrf_k: RRF 平滑常数，越大则排名靠后的文档也能获得较高分数
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = settings.VECTOR_WEIGHT,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = 1.0 - vector_weight
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        """
        混合检索

        流程：
        1. 向量检索取 top_k * 2 个候选
        2. BM25 检索取 top_k * 2 个候选
        3. RRF 融合两个列表
        4. 返回融合后的 top_k 结果

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            融合后的结果列表
        """
        candidate_k = top_k * 2  # 取更多候选以便融合

        # 向量检索
        vector_results = self.vector_store.search(query, top_k=candidate_k)

        # BM25 检索
        bm25_results = self.bm25_retriever.search(query, top_k=candidate_k)

        # RRF 融合
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results)

        logger.info(
            f"混合检索: query='{query[:30]}...', "
            f"向量候选={len(vector_results)}, BM25候选={len(bm25_results)}, "
            f"融合后={len(fused[:top_k])}"
        )

        return fused[:top_k]

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[dict],
        bm25_results: list[dict],
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion 算法

        RRF 公式：
        score(d) = Σ (weight_i / (k + rank_i(d)))

        其中 rank_i(d) 是文档 d 在第 i 个列表中的排名（从 1 开始）

        直觉：排名第 1 的文档得分 = weight/(k+1)，
             排名第 2 的得分 = weight/(k+2)，以此类推。
             k 越大，排名间的分数差异越小。
        """
        # 用文档内容的前100字符作为去重key
        doc_scores: dict[str, dict] = {}

        # 处理向量检索结果
        for rank, result in enumerate(vector_results, start=1):
            key = result["content"][:100]
            rrf_score = self.vector_weight / (self.rrf_k + rank)

            if key not in doc_scores:
                doc_scores[key] = {
                    "content": result["content"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "vector_rank": rank,
                    "bm25_rank": None,
                }
            doc_scores[key]["rrf_score"] += rrf_score
            doc_scores[key]["vector_rank"] = rank

        # 处理 BM25 结果
        for rank, result in enumerate(bm25_results, start=1):
            key = result["content"][:100]
            rrf_score = self.bm25_weight / (self.rrf_k + rank)

            if key not in doc_scores:
                doc_scores[key] = {
                    "content": result["content"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": None,
                }
            doc_scores[key]["rrf_score"] += rrf_score
            doc_scores[key]["bm25_rank"] = rank

        # 按 RRF 分数降序排列
        sorted_results = sorted(
            doc_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        # 转换为统一格式
        return [
            {
                "content": r["content"],
                "metadata": r["metadata"],
                "score": r["rrf_score"],
                "vector_rank": r.get("vector_rank"),
                "bm25_rank": r.get("bm25_rank"),
            }
            for r in sorted_results
        ]

    def search_vector_only(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        """仅使用向量检索（对比测试用）"""
        results = self.vector_store.search(query, top_k=top_k)
        return [
            {
                "content": r["content"],
                "metadata": r["metadata"],
                "score": 1 - r["distance"],  # 余弦距离转相似度
            }
            for r in results
        ]

    def search_bm25_only(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        """仅使用 BM25 检索（对比测试用）"""
        return self.bm25_retriever.search(query, top_k=top_k)
