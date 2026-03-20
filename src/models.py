"""
Pydantic 数据模型
定义 API 请求/响应的数据结构，实现自动参数校验
"""
from pydantic import BaseModel, Field
from enum import Enum


# ==================== 枚举类型 ====================

class RetrievalStrategy(str, Enum):
    """检索策略枚举"""
    VECTOR = "vector"       # 纯向量检索
    BM25 = "bm25"          # 纯关键词检索
    HYBRID = "hybrid"       # 混合检索（默认）


# ==================== 文档相关 ====================

class DocumentInfo(BaseModel):
    """文档信息"""
    source: str = Field(description="文件名")
    chunk_count: int = Field(description="文本块数量")
    status: str = Field(default="indexed", description="状态")


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    documents: list[DocumentInfo]
    total_chunks: int


class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    filename: str
    chunks_created: int
    message: str


# ==================== 问答相关 ====================

class ChatRequest(BaseModel):
    """问答请求"""
    question: str = Field(min_length=1, max_length=2000, description="用户问题")
    conversation_id: str = Field(default="default", description="会话ID，用于多轮对话")
    top_k: int = Field(default=5, ge=1, le=20, description="检索文本块数量")
    strategy: RetrievalStrategy = Field(default=RetrievalStrategy.HYBRID, description="检索策略")


class SourceInfo(BaseModel):
    """引用来源"""
    source: str
    page: str = ""
    score: float = Field(description="相关性得分 (0-1)")
    preview: str = Field(description="文本预览")


class ChatResponse(BaseModel):
    """问答响应"""
    answer: str
    sources: list[SourceInfo]
    conversation_id: str
    strategy_used: str


# ==================== 评估相关 ====================

class EvalQuery(BaseModel):
    """评估查询"""
    question: str = Field(description="测试问题")
    expected_sources: list[str] = Field(default=[], description="期望命中的文档来源")
    expected_keywords: list[str] = Field(default=[], description="期望出现在回答中的关键词")


class EvalResult(BaseModel):
    """单条评估结果"""
    question: str
    answer: str
    source_hit: bool = Field(description="是否命中了期望来源")
    keyword_hit_rate: float = Field(description="关键词命中率 (0-1)")
    retrieval_scores: list[float] = Field(description="检索得分列表")


class EvalReport(BaseModel):
    """评估报告"""
    total_queries: int
    source_hit_rate: float
    avg_keyword_hit_rate: float
    avg_retrieval_score: float
    details: list[EvalResult]
