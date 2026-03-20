"""
完整测试套件
覆盖文档加载、文本分割、BM25 检索、对话管理等模块
所有测试均不依赖外部 API，可离线运行
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_loader import DocumentLoader, Document
from src.text_splitter import TextSplitter, TextChunk
from src.bm25_retriever import BM25Retriever, tokenize
from src.conversation import Conversation, ConversationManager


# ==================== 文档加载测试 ====================

def test_load_txt():
    loader = DocumentLoader()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("这是一段测试文本。\n用于验证文档加载功能。")
        tmp = f.name
    try:
        docs = loader.load(tmp)
        assert len(docs) == 1
        assert "测试文本" in docs[0].content
        assert docs[0].metadata["source"] == os.path.basename(tmp)
        print("✓ test_load_txt PASSED")
    finally:
        os.unlink(tmp)


def test_load_unsupported():
    loader = DocumentLoader()
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
        tmp = f.name
    try:
        loader.load(tmp)
        assert False, "应该抛出 ValueError"
    except ValueError as e:
        assert "不支持" in str(e)
        print("✓ test_load_unsupported PASSED")
    finally:
        os.unlink(tmp)


def test_load_empty_file():
    loader = DocumentLoader()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("")
        tmp = f.name
    try:
        docs = loader.load(tmp)
        assert len(docs) == 0
        print("✓ test_load_empty_file PASSED")
    finally:
        os.unlink(tmp)


# ==================== 文本分割测试 ====================

def test_split_basic():
    splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
    docs = [Document(
        content="第一段内容。" * 10 + "第二段内容。" * 10,
        metadata={"source": "test.txt"},
    )]
    chunks = splitter.split_documents(docs)
    assert len(chunks) >= 2, f"期望至少 2 个块，实际 {len(chunks)}"
    assert all(isinstance(c, TextChunk) for c in chunks)
    print(f"✓ test_split_basic PASSED ({len(chunks)} 个块)")


def test_split_short():
    splitter = TextSplitter(chunk_size=500, chunk_overlap=50)
    docs = [Document(content="短文本", metadata={"source": "s.txt"})]
    chunks = splitter.split_documents(docs)
    assert len(chunks) == 1
    assert chunks[0].content == "短文本"
    print("✓ test_split_short PASSED")


def test_split_preserves_metadata():
    splitter = TextSplitter(chunk_size=30, chunk_overlap=5)
    docs = [Document(
        content="这是来自PDF的内容。" * 5,
        metadata={"source": "test.pdf", "page": 3},
    )]
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["page"] == 3
        assert "chunk_index" in chunk.metadata
    print(f"✓ test_split_preserves_metadata PASSED ({len(chunks)} 块)")


def test_split_empty():
    splitter = TextSplitter()
    assert len(splitter.split_documents([])) == 0
    print("✓ test_split_empty PASSED")


# ==================== BM25 测试 ====================

def test_tokenize():
    tokens = tokenize("Hello 你好 Python3")
    assert "hello" in tokens
    assert "python3" in tokens
    assert "你" in tokens
    assert "好" in tokens
    print(f"✓ test_tokenize PASSED ({len(tokens)} tokens)")


def test_tokenize_empty():
    tokens = tokenize("")
    assert len(tokens) == 0
    print("✓ test_tokenize_empty PASSED")


def test_bm25_build_and_search():
    retriever = BM25Retriever()
    chunks = [
        TextChunk(content="Python 是一种广泛使用的编程语言", metadata={"source": "a.txt", "chunk_index": 0}),
        TextChunk(content="Java 是一种面向对象的编程语言", metadata={"source": "b.txt", "chunk_index": 0}),
        TextChunk(content="机器学习是人工智能的一个分支", metadata={"source": "c.txt", "chunk_index": 0}),
    ]
    retriever.build_index(chunks)

    # 搜索 Python 应该排第一
    results = retriever.search("Python 编程", top_k=2)
    assert len(results) > 0
    assert "Python" in results[0]["content"]

    # 搜索机器学习
    results2 = retriever.search("人工智能 机器学习", top_k=1)
    assert len(results2) > 0
    assert "机器学习" in results2[0]["content"]

    print("✓ test_bm25_build_and_search PASSED")


def test_bm25_empty_index():
    retriever = BM25Retriever()
    retriever.build_index([])
    results = retriever.search("test")
    assert len(results) == 0
    print("✓ test_bm25_empty_index PASSED")


def test_bm25_score_ordering():
    """验证 BM25 分数排序正确"""
    retriever = BM25Retriever()
    chunks = [
        TextChunk(content="深度学习 deep learning 神经网络", metadata={"source": "1", "chunk_index": 0}),
        TextChunk(content="深度学习是机器学习的一个子领域", metadata={"source": "2", "chunk_index": 0}),
        TextChunk(content="今天天气真好适合出去玩", metadata={"source": "3", "chunk_index": 0}),
    ]
    retriever.build_index(chunks)

    results = retriever.search("深度学习", top_k=3)
    # 前两个应该与"深度学习"相关，第三个不相关
    assert len(results) >= 2
    assert results[0]["score"] >= results[1]["score"]
    print("✓ test_bm25_score_ordering PASSED")


# ==================== 对话管理测试 ====================

def test_conversation_basic():
    conv = Conversation(conversation_id="test", max_turns=3)
    conv.add_user_message("你好")
    conv.add_assistant_message("你好！有什么可以帮你？")

    history = conv.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    print("✓ test_conversation_basic PASSED")


def test_conversation_trim():
    conv = Conversation(conversation_id="test", max_turns=2)
    for i in range(5):
        conv.add_user_message(f"问题 {i}")
        conv.add_assistant_message(f"回答 {i}")

    history = conv.get_history()
    assert len(history) <= 4  # max_turns=2 → 4 条消息
    assert "问题 4" in history[-2]["content"]  # 最新的保留
    print("✓ test_conversation_trim PASSED")


def test_conversation_clear():
    conv = Conversation(conversation_id="test")
    conv.add_user_message("hello")
    conv.clear()
    assert len(conv.get_history()) == 0
    print("✓ test_conversation_clear PASSED")


def test_conversation_manager_lru():
    manager = ConversationManager(max_conversations=3)
    for i in range(5):
        manager.get_or_create(f"conv_{i}")

    assert manager.count == 3
    assert "conv_4" in manager.list_conversations()
    assert "conv_0" not in manager.list_conversations()
    print("✓ test_conversation_manager_lru PASSED")


def test_conversation_manager_delete():
    manager = ConversationManager()
    manager.get_or_create("test_conv")
    assert manager.delete("test_conv") is True
    assert manager.delete("nonexistent") is False
    print("✓ test_conversation_manager_delete PASSED")


def test_conversation_context_summary():
    conv = Conversation(conversation_id="test")
    conv.add_user_message("Python 是什么？")
    conv.add_assistant_message("Python 是一种编程语言。")

    summary = conv.get_context_summary()
    assert "Python" in summary
    assert "用户" in summary
    assert "助手" in summary
    print("✓ test_conversation_context_summary PASSED")


# ==================== 运行所有测试 ====================

if __name__ == "__main__":
    print("=" * 55)
    print("  RAG 知识库问答系统 — 测试套件")
    print("=" * 55)
    print()

    tests = [
        test_load_txt,
        test_load_unsupported,
        test_load_empty_file,
        test_split_basic,
        test_split_short,
        test_split_preserves_metadata,
        test_split_empty,
        test_tokenize,
        test_tokenize_empty,
        test_bm25_build_and_search,
        test_bm25_empty_index,
        test_bm25_score_ordering,
        test_conversation_basic,
        test_conversation_trim,
        test_conversation_clear,
        test_conversation_manager_lru,
        test_conversation_manager_delete,
        test_conversation_context_summary,
    ]

    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗ {test_fn.__name__} FAILED: {e}")
            failed += 1

    print()
    print("=" * 55)
    print(f"  结果: {passed} 通过, {failed} 失败, 共 {len(tests)} 个测试")
    print("=" * 55)
