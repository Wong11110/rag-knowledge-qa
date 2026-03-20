"""
日志模块
统一的日志配置，支持控制台输出和文件输出
"""
import logging
import sys
from config.settings import settings


def get_logger(name: str) -> logging.Logger:
    """
    获取命名 logger 实例

    用法：
        from src.logger import get_logger
        logger = get_logger(__name__)
        logger.info("处理文档完成", extra={"file": "test.pdf", "chunks": 42})

    Args:
        name: logger 名称，通常传入 __name__

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)

    # 格式：时间 | 级别 | 模块名 | 消息
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
