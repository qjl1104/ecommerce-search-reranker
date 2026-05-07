"""
电商搜索相关性蒸馏 - 数据管线
调用 DeepSeek API（兼容 OpenAI SDK）对 (query, item_title) 进行意图推理，
生成包含思维链(CoT)推理过程和 Soft Label(0-1 相关性概率)的伪标签数据。
"""

import json
import os
import asyncio
import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm
from openai import AsyncOpenAI

from src.utils.config import get_config

# ============================================================
# 敏感信息只走环境变量;非敏感(model/并发/延迟)写在 configs/config.yaml 的 teacher 节
#
#   Windows PowerShell:
#     $env:DEEPSEEK_API_KEY = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#   Linux/Mac:
#     export DEEPSEEK_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#
# DeepSeek API 申请地址: https://platform.deepseek.com/
# ============================================================
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# 数据路径（由 download_data.py 自动生成，无需手动下载）
RAW_DATA_PATH = Path("data/esci_train.csv")
OUTPUT_DATA_PATH = Path("data/distilled_data.csv")


# ---------- Prompt 模板 ----------

SYSTEM_PROMPT = """你是一个专业的电商搜索相关性标注专家。
给定一个用户搜索 Query 和一个商品标题 Item Title，你需要：
1. 分析用户 Query 的真实购物意图。
2. 判断该商品标题与用户意图的相关程度。
3. 给出一个 0.0 到 1.0 之间的相关性得分（保留两位小数）。

评分标准：
- 1.0: 完全匹配，商品精准满足用户需求
- 0.7-0.9: 高度相关，商品基本满足用户需求但可能有细微差异
- 0.4-0.6: 部分相关，商品与用户需求有一定关联但不够精准
- 0.1-0.3: 弱相关，商品与用户需求关联较弱
- 0.0: 完全不相关

请严格按以下 JSON 格式输出，不要输出其他内容：
{"reasoning": "你的思维链推理过程", "relevance_score": 0.xx}"""


def build_user_prompt(query: str, item_title: str) -> str:
    """构建单条用户 Prompt"""
    return f"Query: {query}\nItem Title: {item_title}"


# ---------- ESCI 标签到硬标签的映射 ----------

ESCI_LABEL_MAP = {
    "Exact": 1.0,
    "Substitute": 0.7,
    "Complement": 0.3,
    "Irrelevant": 0.0,
}


def load_esci_data(path: Path) -> pd.DataFrame:
    """
    加载预处理后的 ESCI 数据集。
    数据由 download_data.py 生成，CSV 包含列: query, product_title, esci_label, hard_label
    """
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {path}\n"
            f"请先运行数据下载脚本: python -m src.data.download_data"
        )
    df = pd.read_csv(path)
    required_cols = {"query", "product_title", "esci_label", "hard_label"}
    assert required_cols.issubset(df.columns), (
        f"数据集缺少必要列，需要: {required_cols}，实际: {set(df.columns)}"
    )
    return df


# ---------- DeepSeek API 调用 ----------

async def call_deepseek(
    client: AsyncOpenAI,
    query: str,
    item_title: str,
    model: str,
    max_retries: int = 3,
    extra_body: Optional[dict] = None,
) -> dict:
    """
    调用 DeepSeek API 进行单条推理，返回解析后的 JSON 结果。
    包含指数退避重试机制。
    """
    user_prompt = build_user_prompt(query, item_title)

    request_kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    if extra_body:
        request_kwargs["extra_body"] = extra_body

    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content
            result = json.loads(content)

            score = float(result.get("relevance_score", -1))
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"relevance_score 超出 [0,1] 范围: {score}")

            return {
                "reasoning": result.get("reasoning", ""),
                "soft_label": round(score, 2),
            }

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[解析错误] attempt={attempt+1}, error={e}")
            if attempt == max_retries - 1:
                return {"reasoning": "PARSE_ERROR", "soft_label": -1.0}

        except Exception as e:
            wait_time = 2 ** attempt
            print(f"[API错误] attempt={attempt+1}, error={e}, 等待 {wait_time}s 重试")
            await asyncio.sleep(wait_time)
            if attempt == max_retries - 1:
                return {"reasoning": "API_ERROR", "soft_label": -1.0}

    return {"reasoning": "UNKNOWN_ERROR", "soft_label": -1.0}


# ---------- 批处理主流程 ----------

async def process_batch(
    df: pd.DataFrame,
    output_path: Path,
    model: str,
    max_concurrent: int = 5,
    request_delay_seconds: float = 0.2,
    max_retries: int = 3,
    extra_body: Optional[dict] = None,
    checkpoint_interval: int = 100,
) -> pd.DataFrame:
    """
    批量处理数据集，支持断点续传。
    已处理的结果会定期写入 checkpoint 文件。
    """
    client = AsyncOpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    # 断点续传:如果输出文件已存在,加载已处理的数据
    processed_indices = set()
    results = []
    if output_path.exists():
        existing_df = pd.read_csv(output_path)
        if "index" in existing_df.columns:
            processed_indices = set(existing_df["index"].tolist())
        else:
            processed_indices = set(existing_df.index.tolist())
        results = existing_df.to_dict("records")
        print(f"[断点续传] 已加载 {len(processed_indices)} 条已处理数据")

    semaphore = asyncio.Semaphore(max_concurrent)

    async def process_single(idx: int, row: pd.Series) -> Optional[dict]:
        async with semaphore:
            await asyncio.sleep(request_delay_seconds)
            result = await call_deepseek(
                client,
                query=row["query"],
                item_title=row["product_title"],
                model=model,
                max_retries=max_retries,
                extra_body=extra_body,
            )
            return {
                "index": idx,
                "query": row["query"],
                "product_title": row["product_title"],
                "hard_label": row["hard_label"],
                "esci_label": row["esci_label"],
                "soft_label": result["soft_label"],
                "reasoning": result["reasoning"],
            }

    # 在构造 tasks 前就过滤掉已处理的 idx,避免空跑信号量和 sleep
    pending = [
        (idx, row) for idx, row in df.iterrows() if idx not in processed_indices
    ]
    if not pending:
        print("[断点续传] 所有记录已完成,直接返回。")
        result_df = pd.DataFrame(results)
        result_df.to_csv(output_path, index=False)
        valid_df = result_df[result_df["soft_label"] >= 0].reset_index(drop=True)
        return valid_df

    tasks = [process_single(idx, row) for idx, row in pending]

    count = 0
    for coro in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc="调用 DeepSeek API",
    ):
        result = await coro
        if result is not None:
            results.append(result)
            count += 1

            # 定期保存 checkpoint
            if count % checkpoint_interval == 0:
                checkpoint_df = pd.DataFrame(results)
                checkpoint_df.to_csv(output_path, index=False)
                print(f"[Checkpoint] 已保存 {len(results)} 条数据")

    # 最终保存
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_path, index=False)
    print(f"[完成] 共处理 {len(result_df)} 条数据，保存至 {output_path}")

    # 过滤掉调用失败的记录
    valid_df = result_df[result_df["soft_label"] >= 0].reset_index(drop=True)
    fail_count = len(result_df) - len(valid_df)
    if fail_count > 0:
        print(f"[警告] {fail_count} 条数据调用失败，已从结果中过滤")

    return valid_df


# ---------- 主入口 ----------

def parse_args():
    parser = argparse.ArgumentParser(description="电商搜索相关性 - DeepSeek API 标注管线")
    parser.add_argument(
        "--input", type=str, default=str(RAW_DATA_PATH),
        help="输入数据路径 (由 download_data.py 生成)",
    )
    parser.add_argument(
        "--output", type=str, default=str(OUTPUT_DATA_PATH),
        help="输出蒸馏数据路径",
    )
    parser.add_argument(
        "--max_samples", type=int, default=0,
        help="最大处理样本数, 0=全量 (建议先用小样本测试, 如 --max_samples 100)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="API 并发数 (默认读 configs/config.yaml 的 teacher.concurrency)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="DeepSeek model id (默认读 config,env DEEPSEEK_MODEL 亦可覆盖)",
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="配置文件路径",
    )
    return parser.parse_args()


def main():
    """
    主函数入口：
    1. 加载 ESCI 数据
    2. 调用 DeepSeek API 批量生成 Soft Label
    3. 保存蒸馏数据
    """
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    cfg = get_config(args.config)

    # 参数优先级: CLI > env var > config
    teacher_cfg = cfg.teacher
    model = (
        args.model
        or os.environ.get("DEEPSEEK_MODEL")
        or teacher_cfg.model
    )
    concurrency = args.concurrency or teacher_cfg.concurrency
    request_delay = getattr(teacher_cfg, "request_delay_seconds", 0.2)
    max_retries = getattr(teacher_cfg, "max_retries", 3)
    extra_body = getattr(teacher_cfg, "extra_body", None)

    print("=" * 60)
    print("电商搜索相关性蒸馏 - 数据管线")
    print("=" * 60)
    print(f"Teacher model  : {model}")
    print(f"Concurrency    : {concurrency}")
    print(f"Request delay  : {request_delay}s")
    if extra_body:
        print(f"Extra body     : {extra_body}")

    # 加载数据
    print(f"\n[1/2] 加载 ESCI 数据: {input_path}")
    df = load_esci_data(input_path)

    # 可选：限制样本数
    if args.max_samples > 0:
        df = df.sample(n=min(args.max_samples, len(df)), random_state=42).reset_index(drop=True)

    print(f"  数据量: {len(df)}")
    print(f"  标签分布:\n{df['esci_label'].value_counts().to_string()}")

    # 批量处理
    print(f"\n[2/2] 开始调用 DeepSeek API 生成 Soft Label...")
    result_df = asyncio.run(
        process_batch(
            df, output_path,
            model=model,
            max_concurrent=concurrency,
            request_delay_seconds=request_delay,
            max_retries=max_retries,
            extra_body=extra_body,
        )
    )

    print(f"\n最终数据统计:")
    print(f"  总量: {len(result_df)}")
    print(f"  Soft Label 均值: {result_df['soft_label'].mean():.4f}")
    print(f"  Soft Label 标准差: {result_df['soft_label'].std():.4f}")


if __name__ == "__main__":
    main()
