"""
电商搜索相关性蒸馏 - 数据下载与预处理脚本
从 HuggingFace 自动下载 Amazon ESCI 数据集，预处理为项目所需格式。
"""

import os
import shutil
import argparse
from pathlib import Path

# ============================================================
# 修复 Windows 下 HuggingFace Hub 符号链接问题 (WinError 14007)
# 必须在 import huggingface_hub / datasets 之前 patch
# ============================================================
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import huggingface_hub.file_download as _hf_dl

_original_create_symlink = _hf_dl._create_symlink


def _patched_create_symlink(src: str, dst: str, new_blob: bool = False) -> None:
    """用文件复制替代符号链接，兼容 Windows 无开发者模式的场景"""
    try:
        _original_create_symlink(src, dst, new_blob)
    except OSError:
        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        shutil.copy2(str(src), str(dst))


_hf_dl._create_symlink = _patched_create_symlink

import pandas as pd
from datasets import load_dataset

# ESCI 标签到硬标签的映射
ESCI_LABEL_MAP = {
    "Exact": 1.0,
    "Substitute": 0.7,
    "Complement": 0.3,
    "Irrelevant": 0.0,
}

# 输出路径
DATA_DIR = Path("data")


def _sample_by_query(df: pd.DataFrame, num_queries: int, seed: int) -> pd.DataFrame:
    """
    按 query 分组采样:随机抽 num_queries 个 query,保留它们的全部候选。
    这保证每个 query 仍有完整的 5-15 个候选,是 ranking 任务的必要条件。
    """
    unique_queries = df["query"].unique()
    n = min(num_queries, len(unique_queries))
    rng = pd.Series(unique_queries).sample(n=n, random_state=seed)
    picked = set(rng.tolist())
    return df[df["query"].isin(picked)].reset_index(drop=True)


def download_and_preprocess(
    locale: str = "us",
    num_queries: int = 0,
    seed: int = 42,
):
    """
    从 HuggingFace 下载 ESCI 数据集并预处理

    数据来源: https://huggingface.co/datasets/tasksource/esci
    原始论文: "Shopping Queries Dataset: A Large-Scale ESCI Benchmark
               for Improving Product Search" (KDD Cup 2022)

    Args:
        locale: 语言/地区筛选,可选 "us" (英语), "es" (西班牙语), "jp" (日语)
        num_queries: 训练集采样的 query 数,0=全量。按 query 分组采样(非按行),
                     保证每个 query 的所有候选都被保留,否则 ranking 任务的
                     per-query NDCG 会失去意义。
        seed: 随机种子
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ESCI 数据集下载与预处理")
    print("=" * 60)

    # ========================================
    # 1. 从 HuggingFace 加载数据
    # ========================================
    print(f"\n[1/3] 从 HuggingFace 加载 ESCI 数据集...")
    print("  数据源: tasksource/esci")
    print("  首次下载可能需要几分钟,请耐心等待...")

    dataset = load_dataset("tasksource/esci")

    print(f"  Train 样本数: {len(dataset['train'])}")
    print(f"  Test 样本数: {len(dataset['test'])}")

    # ========================================
    # 2. 转换为 DataFrame 并筛选
    # ========================================
    print(f"\n[2/3] 预处理数据 (locale={locale})...")

    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    # 按地区筛选
    train_df = train_df[train_df["product_locale"] == locale].reset_index(drop=True)
    test_df = test_df[test_df["product_locale"] == locale].reset_index(drop=True)

    print(f"  筛选后 Train 行数: {len(train_df)} "
          f"(unique queries = {train_df['query'].nunique()})")
    print(f"  筛选后 Test  行数: {len(test_df)}  "
          f"(unique queries = {test_df['query'].nunique()})")

    # 选择需要的列
    keep_cols = ["query", "product_title", "esci_label"]
    train_df = train_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()

    # 添加硬标签
    train_df["hard_label"] = train_df["esci_label"].map(ESCI_LABEL_MAP)
    test_df["hard_label"] = test_df["esci_label"].map(ESCI_LABEL_MAP)

    # 去除 product_title 为空的记录
    train_df = train_df.dropna(subset=["product_title"]).reset_index(drop=True)
    test_df = test_df.dropna(subset=["product_title"]).reset_index(drop=True)

    # 按 query 采样(保证每个 query 的候选完整)
    if num_queries > 0:
        train_df = _sample_by_query(train_df, num_queries, seed)
        # test 按比例采样(1/5),同样按 query 分组
        test_df = _sample_by_query(test_df, max(1, num_queries // 5), seed)
        print(f"  按 query 采样后:")
        print(f"    Train: {len(train_df)} 行 / "
              f"{train_df['query'].nunique()} queries "
              f"(avg {len(train_df)/train_df['query'].nunique():.1f} 候选/query)")
        print(f"    Test:  {len(test_df)} 行 / "
              f"{test_df['query'].nunique()} queries "
              f"(avg {len(test_df)/test_df['query'].nunique():.1f} 候选/query)")

    # ========================================
    # 3. 保存到本地
    # ========================================
    print(f"\n[3/3] 保存预处理数据...")

    train_path = DATA_DIR / "esci_train.csv"
    test_path = DATA_DIR / "esci_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"  Train 数据: {train_path} ({len(train_df)} 条)")
    print(f"  Test 数据:  {test_path} ({len(test_df)} 条)")

    # 统计信息
    print(f"\n标签分布 (Train):")
    print(train_df["esci_label"].value_counts().to_string())
    print(f"\nhard_label 均值: {train_df['hard_label'].mean():.4f}")

    print(f"\n{'=' * 60}")
    print("数据下载与预处理完成！")
    print(f"{'=' * 60}")
    print(f"\n后续步骤:")
    print(f"  1. 运行 data_pipeline.py 调用 DeepSeek API 生成 Soft Label")
    print(f"  2. 运行 distill_trainer.py 进行知识蒸馏训练")
    print(f"  3. 运行 evaluate.py 评测模型效果")


def parse_args():
    parser = argparse.ArgumentParser(description="下载 ESCI 数据集")
    parser.add_argument(
        "--locale", type=str, default="us",
        choices=["us", "es", "jp"],
        help="数据语言/地区: us(英语), es(西班牙语), jp(日语)",
    )
    parser.add_argument(
        "--num_queries", type=int, default=0,
        help="训练集采样的 query 数, 0=全量。按 query 分组采样,保证候选完整。"
             " 建议从 2000 开始(约 10k 行)。",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_preprocess(
        locale=args.locale,
        num_queries=args.num_queries,
        seed=args.seed,
    )
