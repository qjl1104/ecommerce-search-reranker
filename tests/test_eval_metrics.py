import numpy as np
import pandas as pd
import pytest

from src.evaluate import dcg_at_k, ndcg_at_k, compute_grouped_ndcg


def test_dcg_empty():
    assert dcg_at_k(np.array([]), 5) == 0.0


def test_dcg_monotone():
    """把更相关的项排在前面,DCG 应该更高。"""
    ranked_well = np.array([3, 2, 1, 0])
    ranked_bad = np.array([0, 1, 2, 3])
    assert dcg_at_k(ranked_well, 4) > dcg_at_k(ranked_bad, 4)


def test_ndcg_perfect_ranking_is_one():
    y_true = np.array([3, 2, 1, 0])
    y_score = np.array([0.9, 0.7, 0.4, 0.1])
    assert ndcg_at_k(y_true, y_score, k=4) == pytest.approx(1.0)


def test_ndcg_zero_labels_returns_zero():
    y_true = np.zeros(5)
    y_score = np.random.rand(5)
    assert ndcg_at_k(y_true, y_score, k=5) == 0.0


def test_ndcg_reverse_ranking_is_worse():
    y_true = np.array([3, 2, 1, 0])
    good = np.array([0.9, 0.7, 0.4, 0.1])
    bad = np.array([0.1, 0.4, 0.7, 0.9])
    assert ndcg_at_k(y_true, good, k=4) > ndcg_at_k(y_true, bad, k=4)


def test_grouped_ndcg_skips_singleton_groups():
    """只有 1 条候选的 query 不参与 NDCG 计算。"""
    df = pd.DataFrame({
        "query": ["q1", "q1", "q2", "q3", "q3"],
        "hard_label": [1.0, 0.0, 1.0, 1.0, 0.0],
        "pred_score": [0.9, 0.1, 0.5, 0.8, 0.2],
    })
    ndcg = compute_grouped_ndcg(df, k=10)
    # q1 and q3 are perfect rankings, q2 is skipped
    assert ndcg == pytest.approx(1.0)


def test_grouped_ndcg_empty():
    df = pd.DataFrame({"query": [], "hard_label": [], "pred_score": []})
    assert compute_grouped_ndcg(df) == 0.0
