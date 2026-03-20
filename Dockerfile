FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 先复制依赖文件（利用 Docker 缓存层）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 创建数据目录
RUN mkdir -p data/chroma data/uploads

# 暴露端口
EXPOSE 8000 8501

# 默认启动 FastAPI 服务
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
