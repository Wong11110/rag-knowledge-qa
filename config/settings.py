"""
项目配置管理
从 .env 文件或环境变量中加载配置，集中管理所有可调参数
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """集中管理所有配置项"""

    # ==================== LLM API ====================
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")  # 留空则用 OpenAI 官方地址
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gpt-3.5-turbo")

    # Embedding 来源：openai = 调用 API，local = 使用 ChromaDB 内置本地模型（免费，无需 API）
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")

    # ==================== ChromaDB ====================
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")

    # ==================== File Upload ====================
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./data/uploads")
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "20"))

    # ==================== Text Splitting ====================
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ==================== Retrieval ====================
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # 混合检索权重：向量检索占比（0-1），BM25 占比 = 1 - VECTOR_WEIGHT
    VECTOR_WEIGHT: float = float(os.getenv("VECTOR_WEIGHT", "0.7"))

    # ==================== Conversation ====================
    MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "10"))

    # ==================== Server ====================
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Supported file types
    SUPPORTED_EXTENSIONS: list[str] = [".pdf", ".txt", ".md", ".docx"]

    @classmethod
    def validate(cls) -> bool:
        """验证必要配置是否存在"""
        if not cls.OPENAI_API_KEY:
            raise ValueError("请在 .env 文件中设置 OPENAI_API_KEY")
        return True


settings = Settings()
