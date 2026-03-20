"""
健康检查路由
用于 Docker 容器健康检查和运维监控
"""
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    """健康检查接口"""
    return {"status": "ok", "service": "rag-knowledge-qa"}
