"""
电商搜索相关性蒸馏 - 评测模块
计算模型在测试集上的 AUC 和 NDCG@10 指标。

- AUC: 衡量模型全局排序质量（区分正负样本的能力）
- NDCG@10: 衡量 Top-K 排序质量（按 query 分组计算）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


# ---------- 指标计算 ----------

def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    计算 AUC (Area Under the ROC Curve)

    Args:
        y_true: 真实二值标签 (0 或 1)
        y_score: 模型预测得分 (连续值)
    Returns:
        AUC 值
    """
    if len(np.unique(y_true)) < 2:
        print("[警告] 标签中只有一个类别，AUC 无法计算，返回 0.0")
        return 0.0
    return roc_auc_score(y_true, y_score)


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """计算 DCG@K"""
    relevances = relevances[:k]
    if len(relevances) == 0:
        return 0.0
    discounts = np.log2(np.arange(len(relevances)) + 2)
    return np.sum(relevances / discounts)


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    """
    计算单个 query 的 NDCG@K

    Args:
        y_true: 真实相关性标签 (可以是多级相关性)
        y_score: 模型预测得分
        k: Top-K 截断位置
    Returns:
        NDCG@K 值
    """
    # 按预测得分降序排列
    sorted_indices = np.argsort(-y_score)
    sorted_relevances = y_true[sorted_indices]

    # 计算 DCG@K
    dcg = dcg_at_k(sorted_relevances, k)

    # 计算理想 DCG@K (IDCG)
    ideal_relevances = np.sort(y_true)[::-1]
    idcg = dcg_at_k(ideal_relevances, k)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_grouped_ndcg(
    df: pd.DataFrame,
    score_col: str = "pred_score",
    label_col: str = "hard_label",
    group_col: str = "query",
    k: int = 10,
) -> float:
    """
    按 query 分组计算平均 NDCG@K

    Args:
        df: 包含预测得分和真实标签的 DataFrame
        score_col: 预测得分列名
        label_col: 真实标签列名
        group_col: 分组列名 (通常为 query)
        k: Top-K 截断位置
    Returns:
        所有 query 的平均 NDCG@K
    """
    ndcg_scores = []
    for _, group in df.groupby(group_col):
        if len(group) < 2:
            continue
        y_true = group[label_col].values
        y_score = group[score_col].values
        ndcg = ndcg_at_k(y_true, y_score, k=k)
        ndcg_scores.append(ndcg)

    if len(ndcg_scores) == 0:
        print("[警告] 没有足够的分组数据来计算 NDCG")
        return 0.0

    return np.mean(ndcg_scores)


# ---------- 模型推理 ----------

@torch.no_grad()
def predict_scores(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    queries: list[str],
    titles: list[str],
    batch_size: int = 64,
    max_length: int = 256,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    使用 Cross-Encoder 模型批量推理预测得分

    Args:
        model: 已加载的 Cross-Encoder 模型
        tokenizer: 对应的 tokenizer
        queries: query 列表
        titles: item title 列表
        batch_size: 推理批大小
        max_length: 最大序列长度
        device: 计算设备
    Returns:
        预测得分数组 (经过 sigmoid 映射到 0-1)
    """
    model.eval()
    all_scores = []

    for i in tqdm(range(0, len(queries), batch_size), desc="模型推理"):
        batch_queries = queries[i : i + batch_size]
        batch_titles = titles[i : i + batch_size]

        encoding = tokenizer(
            batch_queries,
            batch_titles,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        outputs = model(**encoding)
        logits = outputs.logits.squeeze(-1)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(scores)

    return np.concatenate(all_scores, axis=0)


# ---------- 评测主流程 ----------

def evaluate(
    model_path: str,
    test_data_path: str,
    binary_threshold: float = 0.5,
    k: int = 10,
    batch_size: int = 64,
    max_length: int = 256,
) -> dict:
    """
    完整评测流程

    Args:
        model_path: 训练好的模型路径
        test_data_path: 测试数据路径 (CSV)
        binary_threshold: 将 hard_label 二值化的阈值（用于 AUC）
        k: NDCG 的截断位置
        batch_size: 推理批大小
        max_length: 最大序列长度
    Returns:
        包含各项指标的字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] {device}")

    # 加载模型
    print(f"[加载模型] {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

    # 加载测试数据
    print(f"[加载数据] {test_data_path}")
    df = pd.read_csv(test_data_path)
    assert {"query", "product_title", "hard_label"}.issubset(df.columns)
    print(f"  数据量: {len(df)}")
    print(f"  Query 数: {df['query'].nunique()}")

    # 推理
    pred_scores = predict_scores(
        model, tokenizer,
        queries=df["query"].tolist(),
        titles=df["product_title"].tolist(),
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    df["pred_score"] = pred_scores

    # 计算 AUC（需要二值标签）
    binary_labels = (df["hard_label"] >= binary_threshold).astype(int).values
    auc = compute_auc(binary_labels, pred_scores)

    # 计算 NDCG@K（按 query 分组，使用多级相关性标签）
    ndcg = compute_grouped_ndcg(df, score_col="pred_score", label_col="hard_label", k=k)

    results = {
        "AUC": auc,
        f"NDCG@{k}": ndcg,
        "num_samples": len(df),
        "num_queries": df["query"].nunique(),
        "pred_score_mean": pred_scores.mean(),
        "pred_score_std": pred_scores.std(),
    }

    # 打印结果
    print("\n" + "=" * 50)
    print("           评测结果")
    print("=" * 50)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:.4f}")
        else:
            print(f"  {key:20s}: {value}")
    print("=" * 50)

    return results


# ---------- 主入口 ----------

def parse_args():
    parser = argparse.ArgumentParser(description="电商搜索相关性 - 模型评测")
    parser.add_argument(
        "--model_path", type=str, default="output/distilled_model/best",
        help="训练好的模型路径",
    )
    parser.add_argument(
        "--test_data", type=str, default="data/distilled_data.csv",
        help="测试数据路径 (CSV)，⚠️ 实际使用时应为独立测试集",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--k", type=int, default=10, help="NDCG@K 的 K 值")
    parser.add_argument(
        "--binary_threshold", type=float, default=0.5,
        help="硬标签二值化阈值（用于 AUC 计算）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate(
        model_path=args.model_path,
        test_data_path=args.test_data,
        binary_threshold=args.binary_threshold,
        k=args.k,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
