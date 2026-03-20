"""
QA 问答链（增强版）
支持混合检索策略、多轮对话记忆

RAG 流程：
  用户提问 → [对话上下文改写] → [混合检索] → [组装 Prompt] → [LLM 生成] → 回答
"""
from openai import OpenAI

from src.vector_store import VectorStore
from src.bm25_retriever import BM25Retriever
from src.hybrid_retriever import HybridRetriever
from src.conversation import Conversation, ConversationManager
from src.models import RetrievalStrategy
from src.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

# ==================== Prompt 模板 ====================

SYSTEM_PROMPT = """你是一个知识库问答助手。请根据以下参考资料回答用户的问题。

要求：
1. 只基于提供的参考资料回答，不要编造信息
2. 如果参考资料中没有相关内容，请明确告知用户"知识库中未找到相关信息"
3. 回答要简洁准确，必要时引用具体来源（用 [来源X] 标注）
4. 使用中文回答

{history_context}"""

CONTEXT_TEMPLATE = """
参考资料：
{context}

---
用户问题：{question}
"""

# 用于多轮对话中改写用户问题（解决指代消歧）
REWRITE_PROMPT = """基于以下对话历史，将用户的最新问题改写为一个独立的、完整的问题。
如果最新问题已经足够清晰，直接返回原问题。只返回改写后的问题，不要其他内容。

对话历史：
{history}

最新问题：{question}

改写后的问题："""


class QAChain:
    """
    RAG 问答链（增强版）

    相比基础版新增：
    - 多种检索策略（向量/BM25/混合）
    - 多轮对话记忆
    - 问题改写（解决多轮对话中的指代问题）
    - 流式输出
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = HybridRetriever(vector_store, bm25_retriever)
        self.conversation_manager = ConversationManager()

        # 构建 OpenAI 客户端（支持自定义 base_url，兼容 DeepSeek 等第三方 API）
        client_kwargs = {"api_key": settings.OPENAI_API_KEY}
        if settings.OPENAI_BASE_URL:
            client_kwargs["base_url"] = settings.OPENAI_BASE_URL
        self.client = OpenAI(**client_kwargs)
        self.model = settings.CHAT_MODEL

    def ask(
        self,
        question: str,
        conversation_id: str = "default",
        top_k: int = settings.TOP_K,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
    ) -> dict:
        """
        对知识库进行提问

        Args:
            question: 用户问题
            conversation_id: 会话 ID（不同 ID 的对话互相隔离）
            top_k: 检索的文本块数量
            strategy: 检索策略

        Returns:
            dict 包含 answer, sources, conversation_id, strategy_used
        """
        conversation = self.conversation_manager.get_or_create(conversation_id)

        # Step 1: 如果有对话历史，先改写问题（解决指代消歧）
        search_query = question
        if conversation.messages:
            search_query = self._rewrite_question(question, conversation)
            if search_query != question:
                logger.info(f"问题改写: '{question}' → '{search_query}'")

        # Step 2: 根据策略执行检索
        search_results = self._retrieve(search_query, top_k, strategy)

        if not search_results:
            answer = "知识库中没有找到相关内容，请先上传文档。"
            conversation.add_user_message(question)
            conversation.add_assistant_message(answer)
            return {
                "answer": answer,
                "sources": [],
                "conversation_id": conversation_id,
                "strategy_used": strategy.value,
            }

        # Step 3: 构建上下文
        context_parts = []
        sources = []
        for i, result in enumerate(search_results):
            source_info = result["metadata"].get("source", "未知来源")
            page_info = result["metadata"].get("page", "")
            source_label = f"{source_info}"
            if page_info:
                source_label += f" (第{page_info}页)"

            context_parts.append(f"[来源{i+1}: {source_label}]\n{result['content']}")
            sources.append({
                "source": source_info,
                "page": str(page_info),
                "score": round(result.get("score", 0), 4),
                "preview": result["content"][:150] + "...",
            })

        context = "\n\n".join(context_parts)

        # Step 4: 构建 messages（包含对话历史）
        history_context = ""
        if conversation.messages:
            summary = conversation.get_context_summary()
            history_context = f"\n以下是之前的对话记录，请结合上下文理解用户的问题：\n{summary}\n"

        system_msg = SYSTEM_PROMPT.format(history_context=history_context)
        user_msg = CONTEXT_TEMPLATE.format(context=context, question=question)

        # Step 5: 调用 LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=1024,
        )

        answer = response.choices[0].message.content

        # Step 6: 更新对话历史
        conversation.add_user_message(question)
        conversation.add_assistant_message(answer)

        logger.info(
            f"问答完成: strategy={strategy.value}, sources={len(sources)}, "
            f"conversation={conversation_id}"
        )

        return {
            "answer": answer,
            "sources": sources,
            "conversation_id": conversation_id,
            "strategy_used": strategy.value,
        }

    def ask_stream(
        self,
        question: str,
        conversation_id: str = "default",
        top_k: int = settings.TOP_K,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
    ):
        """
        流式问答（用于 Streamlit 逐字输出）

        Yields:
            str: 逐个 token
        """
        conversation = self.conversation_manager.get_or_create(conversation_id)

        # 改写问题
        search_query = question
        if conversation.messages:
            search_query = self._rewrite_question(question, conversation)

        # 检索
        search_results = self._retrieve(search_query, top_k, strategy)

        if not search_results:
            yield "知识库中没有找到相关内容，请先上传文档。"
            return

        # 构建 prompt
        context_parts = []
        for i, result in enumerate(search_results):
            source = result["metadata"].get("source", "未知")
            context_parts.append(f"[来源{i+1}: {source}]\n{result['content']}")

        context = "\n\n".join(context_parts)

        history_context = ""
        if conversation.messages:
            summary = conversation.get_context_summary()
            history_context = f"\n以下是之前的对话记录：\n{summary}\n"

        system_msg = SYSTEM_PROMPT.format(history_context=history_context)
        user_msg = CONTEXT_TEMPLATE.format(context=context, question=question)

        # 流式调用
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=1024,
            stream=True,
        )

        full_answer = []
        for chunk in stream:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_answer.append(token)
                yield token

        # 更新对话历史
        conversation.add_user_message(question)
        conversation.add_assistant_message("".join(full_answer))

    def _retrieve(
        self,
        query: str,
        top_k: int,
        strategy: RetrievalStrategy,
    ) -> list[dict]:
        """根据策略执行检索"""
        if strategy == RetrievalStrategy.VECTOR:
            results = self.hybrid_retriever.search_vector_only(query, top_k)
        elif strategy == RetrievalStrategy.BM25:
            results = self.hybrid_retriever.search_bm25_only(query, top_k)
        else:
            results = self.hybrid_retriever.search(query, top_k)
        return results

    def _rewrite_question(self, question: str, conversation: Conversation) -> str:
        """
        利用 LLM 改写问题，解决多轮对话中的指代消歧

        例如：
        - 历史: "Python 是什么？" → 追问: "它的创建者是谁？"
        - 改写为: "Python 的创建者是谁？"
        """
        history = conversation.get_context_summary()
        if not history:
            return question

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": REWRITE_PROMPT.format(
                        history=history, question=question
                    ),
                }],
                temperature=0,
                max_tokens=200,
            )
            rewritten = response.choices[0].message.content.strip()
            return rewritten if rewritten else question
        except Exception as e:
            logger.warning(f"问题改写失败: {e}")
            return question
            