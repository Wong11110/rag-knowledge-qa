"""
文档管理路由
提供文档上传、列表、删除等 CRUD 接口
"""
import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException

from src.models import DocumentUploadResponse, DocumentListResponse, DocumentInfo
from src.logger import get_logger
from api.dependencies import (
    get_vector_store,
    get_bm25_retriever,
    get_document_loader,
    get_text_splitter,
)
from config.settings import settings

router = APIRouter(prefix="/documents", tags=["documents"])
logger = get_logger(__name__)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档并导入知识库

    支持格式: PDF, TXT, Markdown, DOCX
    文档会被自动解析、分割、向量化并存入知识库
    """
    # 校验文件扩展名
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}，支持: {settings.SUPPORTED_EXTENSIONS}"
        )

    # 校验文件大小
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大: {size_mb:.1f}MB，最大允许: {settings.MAX_FILE_SIZE_MB}MB"
        )

    # 保存到临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # 加载文档
        loader = get_document_loader()
        documents = loader.load(tmp_path)

        if not documents:
            raise HTTPException(status_code=400, detail="文档内容为空")

        # 分割
        splitter = get_text_splitter()
        chunks = splitter.split_documents(documents)

        # 写入向量库
        vector_store = get_vector_store()
        count = vector_store.add_chunks(chunks)

        # 同步更新 BM25 索引
        bm25 = get_bm25_retriever()
        # 重新获取所有 chunks 来重建 BM25 索引
        _rebuild_bm25_index(bm25, vector_store)

        logger.info(f"文档上传成功: {file.filename}, {count} 个文本块")

        return DocumentUploadResponse(
            filename=file.filename,
            chunks_created=count,
            message=f"成功导入 {count} 个文本块",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文档上传失败: {file.filename}, error={e}")
        raise HTTPException(status_code=500, detail=f"处理文档失败: {str(e)}")
    finally:
        os.unlink(tmp_path)


@router.get("/list", response_model=DocumentListResponse)
def list_documents():
    """列出知识库中的所有文档"""
    vector_store = get_vector_store()
    stats = vector_store.get_collection_stats()

    # 从 ChromaDB 获取所有文档的元数据来统计
    collection = vector_store.collection
    all_data = collection.get(include=["metadatas"])

    # 按 source 分组统计
    source_counts: dict[str, int] = {}
    for meta in all_data["metadatas"]:
        source = meta.get("source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1

    documents = [
        DocumentInfo(source=source, chunk_count=count)
        for source, count in sorted(source_counts.items())
    ]

    return DocumentListResponse(
        documents=documents,
        total_chunks=stats["total_chunks"],
    )


@router.delete("/clear")
def clear_knowledge_base():
    """清空知识库"""
    vector_store = get_vector_store()
    vector_store.clear()

    bm25 = get_bm25_retriever()
    bm25.build_index([])

    logger.info("知识库已清空")
    return {"message": "知识库已清空"}


def _rebuild_bm25_index(bm25: BM25Retriever, vector_store: VectorStore):
    """从向量库中重建 BM25 索引"""
    from src.text_splitter import TextChunk

    collection = vector_store.collection
    all_data = collection.get(include=["documents", "metadatas"])

    chunks = []
    for doc, meta in zip(all_data["documents"], all_data["metadatas"]):
        chunks.append(TextChunk(content=doc, metadata=meta))

    bm25.build_index(chunks)
