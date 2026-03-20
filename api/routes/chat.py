"""
问答路由
提供单轮问答和流式问答接口
"""
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.models import ChatRequest, ChatResponse, SourceInfo
from src.logger import get_logger
from api.dependencies import get_qa_chain

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger(__name__)


@router.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    """
    知识库问答

    支持多轮对话（通过 conversation_id 区分会话）
    支持三种检索策略：vector / bm25 / hybrid
    """
    qa_chain = get_qa_chain()

    result = qa_chain.ask(
        question=request.question,
        conversation_id=request.conversation_id,
        top_k=request.top_k,
        strategy=request.strategy,
    )

    sources = [
        SourceInfo(
            source=s["source"],
            page=s.get("page", ""),
            score=s.get("score", 0),
            preview=s.get("preview", ""),
        )
        for s in result["sources"]
    ]

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        conversation_id=result["conversation_id"],
        strategy_used=result["strategy_used"],
    )


@router.post("/ask/stream")
def ask_question_stream(request: ChatRequest):
    """
    流式问答

    使用 Server-Sent Events (SSE) 逐 token 返回回答
    前端可用 EventSource API 接收
    """
    qa_chain = get_qa_chain()

    def generate():
        for token in qa_chain.ask_stream(
            question=request.question,
            conversation_id=request.conversation_id,
            top_k=request.top_k,
            strategy=request.strategy,
        ):
            # SSE 格式
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
