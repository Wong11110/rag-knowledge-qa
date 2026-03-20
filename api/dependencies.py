"""
FastAPI 依赖注入
集中管理所有共享组件的生命周期
"""
from functools import lru_cache

from src.vector_store import VectorStore
from src.bm25_retriever import BM25Retriever
from src.qa_chain import QAChain
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


@lru_cache()
def get_vector_store() -> VectorStore:
    """获取向量存储实例（单例）"""
    settings.validate()
    return VectorStore()


@lru_cache()
def get_bm25_retriever() -> BM25Retriever:
    """获取 BM25 检索器实例（单例）"""
    return BM25Retriever()


@lru_cache()
def get_qa_chain() -> QAChain:
    """获取问答链实例（单例）"""
    return QAChain(
        vector_store=get_vector_store(),
        bm25_retriever=get_bm25_retriever(),
    )


def get_document_loader() -> DocumentLoader:
    return DocumentLoader()


def get_text_splitter() -> TextSplitter:
    return TextSplitter()
