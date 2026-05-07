"""
FastAPI 推理服务压测脚本

用法:
  # 先启动服务
  python -m uvicorn src.serve.api:app --host 0.0.0.0 --port 8000

  # 再跑压测(另一个终端)
  python scripts/benchmark_api.py --host http://localhost:8000 \
      --candidates 64 --total 500 --concurrency 8

输出 p50 / p95 / p99 延迟和 QPS。
"""
import argparse
import asyncio
import random
import statistics
import string
import time

import httpx


def _rand_phrase(n_words: int) -> str:
    words = []
    for _ in range(n_words):
        k = random.randint(3, 8)
        words.append("".join(random.choices(string.ascii_lowercase, k=k)))
    return " ".join(words)


def build_payload(num_candidates: int) -> dict:
    return {
        "query": _rand_phrase(random.randint(2, 5)),
        "items": [
            {"id": f"prod_{i}", "title": _rand_phrase(random.randint(5, 12))}
            for i in range(num_candidates)
        ],
    }


async def one_request(client: httpx.AsyncClient, url: str, payload: dict) -> float:
    t0 = time.perf_counter()
    r = await client.post(url, json=payload, timeout=30.0)
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000


async def worker(
    client: httpx.AsyncClient, url: str, num_candidates: int,
    task_queue: asyncio.Queue, latencies: list, errors: list,
):
    while True:
        try:
            _ = await task_queue.get()
        except asyncio.CancelledError:
            return
        if _ is None:
            task_queue.task_done()
            return
        try:
            ms = await one_request(client, url, build_payload(num_candidates))
            latencies.append(ms)
        except Exception as e:
            errors.append(repr(e))
        finally:
            task_queue.task_done()


async def run_benchmark(
    host: str, candidates: int, total: int, concurrency: int, warmup: int,
):
    url = host.rstrip("/") + "/api/v1/rerank"

    async with httpx.AsyncClient(trust_env=False) as client:
        # Health check(非致命,失败就跳过)
        try:
            r = await client.get(host.rstrip("/") + "/health", timeout=10)
            try:
                body = r.json()
            except Exception:
                body = r.text[:100]
            print(f"[health] {r.status_code} {body}")
        except Exception as e:
            print(f"[health] 失败: {e} (跳过,继续压测)")

        # Warmup(不统计)
        if warmup > 0:
            print(f"[warmup] 发 {warmup} 请求热模型 (忽略耗时)")
            for _ in range(warmup):
                try:
                    await one_request(client, url, build_payload(candidates))
                except Exception:
                    pass

        # 正式压测
        print(
            f"[bench] url={url} | candidates/req={candidates} | "
            f"total={total} | concurrency={concurrency}"
        )
        task_queue: asyncio.Queue = asyncio.Queue()
        latencies: list[float] = []
        errors: list[str] = []

        workers = [
            asyncio.create_task(
                worker(client, url, candidates, task_queue, latencies, errors)
            )
            for _ in range(concurrency)
        ]

        start = time.perf_counter()
        for _ in range(total):
            await task_queue.put(1)
        for _ in range(concurrency):
            await task_queue.put(None)

        await task_queue.join()
        for w in workers:
            w.cancel()
        wall = time.perf_counter() - start

    # 统计
    print()
    print("=" * 60)
    print(f"完成请求 : {len(latencies)} / {total}")
    print(f"失败请求 : {len(errors)}")
    print(f"壁钟耗时 : {wall:.2f}s")
    if len(latencies) > 0:
        qps = len(latencies) / wall
        latencies.sort()
        def pct(p):
            idx = int(len(latencies) * p)
            return latencies[min(idx, len(latencies) - 1)]
        print(f"QPS      : {qps:.1f}")
        print(f"p50 (ms) : {pct(0.50):.2f}")
        print(f"p95 (ms) : {pct(0.95):.2f}")
        print(f"p99 (ms) : {pct(0.99):.2f}")
        print(f"mean(ms) : {statistics.mean(latencies):.2f}")
        print(f"max (ms) : {latencies[-1]:.2f}")
    if errors:
        print("\n错误采样 (前 5 条):")
        for e in errors[:5]:
            print(" -", e)
    print("=" * 60)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="http://localhost:8000")
    p.add_argument("--candidates", type=int, default=64,
                   help="每次请求的候选 item 数")
    p.add_argument("--total", type=int, default=500,
                   help="总请求数")
    p.add_argument("--concurrency", type=int, default=8,
                   help="并发连接数")
    p.add_argument("--warmup", type=int, default=5,
                   help="预热请求数(不计入统计)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(42)
    asyncio.run(run_benchmark(
        host=args.host,
        candidates=args.candidates,
        total=args.total,
        concurrency=args.concurrency,
        warmup=args.warmup,
    ))
