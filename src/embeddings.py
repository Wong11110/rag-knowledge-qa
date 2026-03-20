"""
Embedding 生成器
支持两种模式：
1. OpenAI API — 调用远程模型（需要 API Key + 网络）
2. 本地模式 — 使用 ChromaDB 内置的 ONNX 模型（免费，离线可用）
"""
from openai import OpenAI

from config.settings import settings


class EmbeddingGenerator:
    """
    使用 OpenAI API 生成文本的向量表示

    向量（Embedding）是将文本映射到高维空间中的数值数组，
    语义相近的文本在向量空间中距离更近，这是 RAG 检索的基础。
    """

    def __init__(self, model: str = settings.EMBEDDING_MODEL):
        client_kwargs = {"api_key": settings.OPENAI_API_KEY}
        if settings.OPENAI_BASE_URL:
            client_kwargs["base_url"] = settings.OPENAI_BASE_URL
        self.client = OpenAI(**client_kwargs)
        self.model = model

    def embed_text(self, text: str) -> list[float]:
        """将单条文本转为向量"""
        response = self.client.embeddings.create(
            input=text,
            model=self.model,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量将文本转为向量（减少 API 调用次数）"""
        if not texts:
            return []

        batch_size = 2048
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model,
            )
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([d.embedding for d in sorted_data])

        return all_embeddings


class LocalEmbeddingFunction:
    """
    使用 ChromaDB 内置的本地 Embedding 模型（基于 ONNX Runtime）

    优点：免费、无需 API Key、离线可用
    缺点：效果略逊于 OpenAI text-embedding-3-small，但对于中小规模知识库足够用
    """

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._ef = DefaultEmbeddingFunction()

    def name(self) -> str:
        return "local_default"

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._ef(input)

    def embed_query(self, input) -> list[float]:
        """ChromaDB 在查询时调用此方法"""
        if isinstance(input, str):
            return self._ef([input])[0]
        return self._ef(input)[0]

    def embed_documents(self, input) -> list[list[float]]:
        """ChromaDB 在存储文档时调用此方法"""
        if isinstance(input, str):
            return self._ef([input])
        return self._ef(input)

    def embed_text(self, text: str) -> list[float]:
        """单条文本转向量"""
        return self._ef([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量文本转向量"""
        if not texts:
            return []
        return self._ef(texts)


def get_embedding_provider():
    """
    根据配置返回对应的 Embedding 提供者

    EMBEDDING_PROVIDER=local  → 使用本地模型（推荐国内用户）
    EMBEDDING_PROVIDER=openai → 使用 OpenAI API
    """
    if settings.EMBEDDING_PROVIDER == "openai":
        return EmbeddingGenerator()
    else:
        return LocalEmbeddingFunction()