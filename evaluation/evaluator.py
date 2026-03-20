"""
检索质量评估模块
用于量化评估 RAG 系统的检索和回答质量

评估指标：
1. Source Hit Rate — 检索是否命中了正确的文档来源
2. Keyword Hit Rate — 回答中是否包含期望的关键词
3. Average Retrieval Score — 平均检索相关性得分

使用方法：
    准备评估数据集 → 运行评估 → 生成报告

    evaluator = RAGEvaluator(qa_chain)
    report = evaluator.evaluate(eval_queries)
    evaluator.print_report(report)
"""
from src.qa_chain import QAChain
from src.models import EvalQuery, EvalResult, EvalReport, RetrievalStrategy
from src.logger import get_logger

logger = get_logger(__name__)


class RAGEvaluator:
    """
    RAG 系统评估器

    评估维度：
    - 检索准确性：检索到的文档是否包含正确来源
    - 回答质量：回答是否包含关键信息
    - 检索相关性：检索得分分布

    这在面试中是个加分项——大多数人只会搭建 RAG，
    很少有人会写评估模块来量化系统效果。
    """

    def __init__(self, qa_chain: QAChain):
        self.qa_chain = qa_chain

    def evaluate(
        self,
        queries: list[EvalQuery],
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
    ) -> EvalReport:
        """
        批量评估

        Args:
            queries: 评估查询列表
            strategy: 使用的检索策略

        Returns:
            评估报告
        """
        results = []
        total_source_hits = 0
        total_keyword_rate = 0.0
        all_scores = []

        for i, query in enumerate(queries):
            logger.info(f"评估进度: {i+1}/{len(queries)} - {query.question[:30]}...")

            # 调用问答链（使用独立会话避免干扰）
            result = self.qa_chain.ask(
                question=query.question,
                conversation_id=f"eval_{i}",
                strategy=strategy,
            )

            # 评估来源命中
            source_hit = self._check_source_hit(
                result["sources"], query.expected_sources
            )

            # 评估关键词命中
            keyword_rate = self._check_keyword_hit(
                result["answer"], query.expected_keywords
            )

            # 收集检索得分
            retrieval_scores = [s.get("score", 0) for s in result["sources"]]

            eval_result = EvalResult(
                question=query.question,
                answer=result["answer"],
                source_hit=source_hit,
                keyword_hit_rate=keyword_rate,
                retrieval_scores=retrieval_scores,
            )
            results.append(eval_result)

            total_source_hits += int(source_hit)
            total_keyword_rate += keyword_rate
            all_scores.extend(retrieval_scores)

        # 汇总
        n = len(queries)
        report = EvalReport(
            total_queries=n,
            source_hit_rate=total_source_hits / max(n, 1),
            avg_keyword_hit_rate=total_keyword_rate / max(n, 1),
            avg_retrieval_score=sum(all_scores) / max(len(all_scores), 1),
            details=results,
        )

        return report

    def _check_source_hit(
        self, sources: list[dict], expected: list[str]
    ) -> bool:
        """检查检索结果是否包含期望的来源文档"""
        if not expected:
            return True  # 没有期望来源则默认通过

        retrieved_sources = {s.get("source", "") for s in sources}
        return any(exp in src for exp in expected for src in retrieved_sources)

    def _check_keyword_hit(
        self, answer: str, expected_keywords: list[str]
    ) -> float:
        """计算回答中关键词的命中率"""
        if not expected_keywords:
            return 1.0  # 没有期望关键词则默认通过

        hits = sum(1 for kw in expected_keywords if kw.lower() in answer.lower())
        return hits / len(expected_keywords)

    @staticmethod
    def print_report(report: EvalReport) -> None:
        """打印评估报告"""
        print("\n" + "=" * 60)
        print("  RAG 系统评估报告")
        print("=" * 60)
        print(f"  评估问题数:      {report.total_queries}")
        print(f"  来源命中率:      {report.source_hit_rate:.1%}")
        print(f"  平均关键词命中:  {report.avg_keyword_hit_rate:.1%}")
        print(f"  平均检索得分:    {report.avg_retrieval_score:.4f}")
        print("=" * 60)

        for i, detail in enumerate(report.details):
            status = "PASS" if detail.source_hit and detail.keyword_hit_rate > 0.5 else "FAIL"
            print(f"\n  [{status}] Q{i+1}: {detail.question}")
            print(f"         来源命中: {'是' if detail.source_hit else '否'}")
            print(f"         关键词率: {detail.keyword_hit_rate:.0%}")
            print(f"         回答预览: {detail.answer[:100]}...")

        print("\n" + "=" * 60)


# ==================== 示例评估数据集 ====================

SAMPLE_EVAL_QUERIES = [
    EvalQuery(
        question="这份文档的主要内容是什么？",
        expected_sources=[],
        expected_keywords=[],
    ),
    # 用户可以根据自己的文档自定义评估数据集
    # EvalQuery(
    #     question="Python 的 GIL 是什么？",
    #     expected_sources=["python_guide.pdf"],
    #     expected_keywords=["全局解释器锁", "线程", "GIL"],
    # ),
]
