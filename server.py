"""
FastAPI 服务入口
启动命令: uvicorn server:app --reload --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import health, documents, chat
from src.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

app = FastAPI(
    title="RAG 知识库问答系统 API",
    description="基于 RAG 架构的文档问答 REST API，支持混合检索和多轮对话",
    version="1.0.0",
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc
)

# CORS 配置（允许 Streamlit 前端跨域请求）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(health.router)
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")


@app.on_event("startup")
def startup_event():
    logger.info(f"RAG API 服务启动: http://{settings.API_HOST}:{settings.API_PORT}")
    logger.info(f"Swagger 文档: http://{settings.API_HOST}:{settings.API_PORT}/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
    )
