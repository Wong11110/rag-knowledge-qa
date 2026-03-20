"""
向量数据库（ChromaDB）
负责存储向量、执行相似度检索
"""
import chromadb
from chromadb.config import Settings as ChromaSettings

from src.text_splitter import TextChunk
from src.embeddings import get_embedding_provider
from config.settings import settings


class VectorStore:
    """
    基于 ChromaDB 的向量存储

    ChromaDB 是一个轻量级的向量数据库，支持：
    - 持久化存储到磁盘
    - 基于余弦相似度的向量检索
    - 元数据过滤
    """

    def __init__(
        self,
        collection_name: str = "knowledge_base",
        persist_dir: str = settings.CHROMA_PERSIST_DIR,
    ):
        self.embedding_generator = get_embedding_provider()

        # 初始化 ChromaDB 客户端（持久化模式）
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # 不传 embedding_function，所有 embedding 由我们自己生成
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """将文本块批量写入向量数据库"""
        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        ids = [
            f"{meta.get('source', 'unknown')}_{meta.get('chunk_index', i)}"
            for i, meta in enumerate(metadatas)
        ]

        # 自己生成 embedding
        embeddings = self.embedding_generator.embed_batch(texts)

        clean_metadatas = []
        for meta in metadatas:
            clean = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    clean[k] = v
                else:
                    clean[k] = str(v)
            clean_metadatas.append(clean)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=clean_metadatas,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        """根据查询文本检索最相关的文本块"""
        # 自己生成查询向量
        query_embedding = self.embedding_generator.embed_text(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        for i in range(len(results["ids"][0])):
            search_results.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return search_results

    def get_collection_stats(self) -> dict:
        """获取当前知识库的统计信息"""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.collection.name,
        }

    def clear(self) -> None:
        """清空知识库"""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )