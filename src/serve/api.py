"""
电商搜索相关性蒸馏 - 在线推理服务 (生产级)
"""
import time
from contextlib import asynccontextmanager

import torch
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.utils.logger import setup_logger
from src.utils.config import get_config

logger = setup_logger("serve")
config = get_config()

# 推理安全上限:单请求最多接受多少候选 item,以及单次前向最多处理多少对
MAX_ITEMS_PER_REQUEST = 512
INFERENCE_MINI_BATCH = 64

model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"
use_half = torch.cuda.is_available()


def load_model():
    global model, tokenizer
    model_path = config.serve.model_path

    logger.info(f"Loading Inference Model from [ {model_path} ]")
    logger.info(f"Device: {device} | Half Precision: {use_half}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    model.to(device)

    if use_half:
        model.half()

    dummy_input = tokenizer(
        "warmup query", "warmup title",
        max_length=config.data.max_length, padding="max_length",
        truncation=True, return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        model(**dummy_input)

    logger.info("Model loaded and warmup completed successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    logger.info("Shutting down model serving...")
    global model, tokenizer
    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title=config.project.name,
    version=config.project.version,
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000
    client_host = request.client.host if request.client else "-"
    logger.info(
        f"[{client_host}] {request.method} {request.url.path} "
        f"- {response.status_code} - {process_time:.2f}ms"
    )
    return response


class Item(BaseModel):
    id: str = Field(..., description="商品 ID")
    title: str = Field(..., description="商品标题")


class RerankRequest(BaseModel):
    query: str = Field(..., description="用户搜索 Query", min_length=1, max_length=512)
    items: list[Item] = Field(
        ...,
        description=f"候选商品列表 (最多 {MAX_ITEMS_PER_REQUEST} 个)",
        min_length=1,
        max_length=MAX_ITEMS_PER_REQUEST,
    )


class RankedItem(BaseModel):
    id: str
    title: str
    score: float = Field(..., description="相关性得分 (0-1)")


class RerankResponse(BaseModel):
    query: str
    ranked_items: list[RankedItem]
    latency_ms: float = Field(..., description="推理耗时 (毫秒)")


@torch.no_grad()
def rerank_inference(query: str, titles: list[str]) -> np.ndarray:
    """分 mini-batch 执行推理,避免候选列表较长时一次性塞满显存。"""
    all_scores = []
    for start in range(0, len(titles), INFERENCE_MINI_BATCH):
        chunk_titles = titles[start : start + INFERENCE_MINI_BATCH]
        queries = [query] * len(chunk_titles)

        encoding = tokenizer(
            queries, chunk_titles,
            max_length=config.data.max_length,
            padding=True, truncation=True, return_tensors="pt",
        ).to(device)

        outputs = model(**encoding)
        logits = outputs.logits.squeeze(-1)
        scores = torch.sigmoid(logits).cpu().float().numpy()
        all_scores.append(np.atleast_1d(scores))

    return np.concatenate(all_scores, axis=0)


@app.post("/api/v1/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    if model is None or tokenizer is None:
        logger.error("Rerank requested but model is not loaded.")
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        start_time = time.perf_counter()
        titles = [item.title for item in request.items]
        scores = rerank_inference(request.query, titles)

        sorted_indices = np.argsort(-scores)
        ranked_items = [
            RankedItem(
                id=request.items[idx].id,
                title=request.items[idx].title,
                score=round(float(scores[idx]), 4),
            )
            for idx in sorted_indices
        ]

        latency_ms = (time.perf_counter() - start_time) * 1000
        return RerankResponse(
            query=request.query,
            ranked_items=ranked_items,
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        logger.exception(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Internal inference error")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device,
    }
