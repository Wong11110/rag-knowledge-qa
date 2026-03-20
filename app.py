"""
RAG 知识库问答系统 — Streamlit 前端
功能：文档上传、知识库管理、多策略问答、多轮对话
"""
import os
import tempfile
import streamlit as st

from config.settings import settings
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter, TextChunk
from src.vector_store import VectorStore
from src.bm25_retriever import BM25Retriever
from src.qa_chain import QAChain
from src.models import RetrievalStrategy

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="RAG 知识库问答",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG 知识库问答系统")
st.caption("上传文档 → 构建知识库 → 基于文档内容进行智能问答 | 支持混合检索 + 多轮对话")


# ==================== 初始化组件 ====================
def _rebuild_bm25(bm25: BM25Retriever, vector_store: VectorStore):
    """从向量库重建 BM25 索引"""
    collection = vector_store.collection
    if collection.count() == 0:
        return
    all_data = collection.get(include=["documents", "metadatas"])
    chunks = [
        TextChunk(content=doc, metadata=meta)
        for doc, meta in zip(all_data["documents"], all_data["metadatas"])
    ]
    bm25.build_index(chunks)


@st.cache_resource
def init_components():
    """初始化核心组件（缓存，避免重复创建）"""
    settings.validate()
    vs = VectorStore()
    bm25 = BM25Retriever()
    _rebuild_bm25(bm25, vs)
    qa = QAChain(vector_store=vs, bm25_retriever=bm25)
    return vs, bm25, qa


try:
    vector_store, bm25_retriever, qa_chain = init_components()
except ValueError as e:
    st.error(f"配置错误: {e}")
    st.info("请复制 .env.example 为 .env 并填入你的 OpenAI API Key")
    st.stop()

loader = DocumentLoader()
splitter = TextSplitter()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = "streamlit_default"


# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("📁 知识库管理")

    stats = vector_store.get_collection_stats()
    st.metric("已存储文本块", stats["total_chunks"])
    st.divider()

    # 文件上传
    st.subheader("上传文档")
    uploaded_files = st.file_uploader(
        "支持 PDF、TXT、Markdown、DOCX",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("处理并导入知识库", type="primary"):
        total_chunks = 0
        for uploaded_file in uploaded_files:
            with st.spinner(f"处理中: {uploaded_file.name}"):
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=os.path.splitext(uploaded_file.name)[1],
                ) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                try:
                    documents = loader.load(tmp_path)
                    chunks = splitter.split_documents(documents)
                    count = vector_store.add_chunks(chunks)
                    total_chunks += count
                    st.write(f"  ✓ {uploaded_file.name}: {count} 个文本块")
                except Exception as e:
                    st.error(f"处理 {uploaded_file.name} 失败: {e}")
                finally:
                    os.unlink(tmp_path)

        if total_chunks > 0:
            _rebuild_bm25(bm25_retriever, vector_store)
            st.success(f"导入完成！共添加 {total_chunks} 个文本块")
            st.rerun()

    st.divider()

    # 已导入文档列表
    if stats["total_chunks"] > 0:
        st.subheader("已导入文档")
        all_meta = vector_store.collection.get(include=["metadatas"])
        source_counts = {}
        for meta in all_meta["metadatas"]:
            src = meta.get("source", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1
        for src, cnt in sorted(source_counts.items()):
            st.write(f"  📄 **{src}** ({cnt} 块)")
        st.divider()

    # 检索参数
    st.subheader("⚙️ 检索参数")
    top_k = st.slider("检索数量 (Top-K)", 1, 15, settings.TOP_K)
    strategy = st.selectbox(
        "检索策略",
        options=[s.value for s in RetrievalStrategy],
        index=2,
        format_func=lambda x: {
            "vector": "🔵 向量检索（语义匹配）",
            "bm25": "🟢 BM25（关键词匹配）",
            "hybrid": "🟣 混合检索（推荐）",
        }[x],
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 新对话"):
            st.session_state.messages = []
            st.session_state.conversation_id = f"conv_{id(object())}"
            st.rerun()
    with col2:
        if st.button("🗑️ 清空库"):
            vector_store.clear()
            bm25_retriever.build_index([])
            st.session_state.messages = []
            st.rerun()


# ==================== 主区域：对话 ====================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📎 引用来源"):
                for src in message["sources"]:
                    label = f"**{src['source']}**"
                    if src.get("page"):
                        label += f" 第{src['page']}页"
                    label += f" (得分: {src.get('score', 0):.4f})"
                    st.write(label)
                    st.caption(src["preview"])
        if message.get("strategy"):
            st.caption(f"检索策略: {message['strategy']}")

if prompt := st.chat_input("输入你的问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            result = qa_chain.ask(
                question=prompt,
                conversation_id=st.session_state.conversation_id,
                top_k=top_k,
                strategy=RetrievalStrategy(strategy),
            )

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("📎 引用来源"):
                for src in result["sources"]:
                    label = f"**{src['source']}**"
                    if src.get("page"):
                        label += f" 第{src['page']}页"
                    label += f" (得分: {src.get('score', 0):.4f})"
                    st.write(label)
                    st.caption(src["preview"])

        st.caption(f"检索策略: {result['strategy_used']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "strategy": result["strategy_used"],
    })
