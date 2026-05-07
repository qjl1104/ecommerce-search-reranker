FROM python:3.10-slim

WORKDIR /app

# 先装依赖,充分利用 docker layer 缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir gunicorn

# 只拷源代码和配置;data/ output/ 通过 volume 挂载,不进镜像
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY evaluate.py train.py ./

ENV PYTHONPATH=/app
ENV PORT=8000
EXPOSE 8000

# 推理模型在 worker 进程中全量加载,workers=4 会打 4 倍显存/内存。
# 生产部署默认只开 1 个 worker,必要时通过环境变量 WEB_CONCURRENCY 调整。
ENV WEB_CONCURRENCY=1

CMD ["gunicorn", "src.serve.api:app", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--timeout", "120"]
