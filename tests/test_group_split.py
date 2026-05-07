import pandas as pd

from src.training.trainer import DistillTrainer


def _make_df(n_queries=20, items_per_query=5):
    rows = []
    for q in range(n_queries):
        for i in range(items_per_query):
            rows.append({
                "query": f"query_{q}",
                "product_title": f"title_{q}_{i}",
                "hard_label": 1.0 if i == 0 else 0.0,
                "soft_label": 0.9 if i == 0 else 0.1,
            })
    return pd.DataFrame(rows)


def test_group_split_no_query_leakage():
    """同一 query 的所有候选必须全部在一侧。"""
    df = _make_df()
    train_df, val_df = DistillTrainer._group_split(df, val_ratio=0.2, seed=42)
    train_q = set(train_df["query"])
    val_q = set(val_df["query"])
    assert train_q.isdisjoint(val_q), (
        f"Query leaked: {train_q & val_q}"
    )
    # 并集应覆盖所有 query
    assert train_q | val_q == set(df["query"])


def test_group_split_ratio_approximate():
    df = _make_df(n_queries=100)
    train_df, val_df = DistillTrainer._group_split(df, val_ratio=0.1, seed=42)
    n_total = df["query"].nunique()
    n_val = val_df["query"].nunique()
    assert abs(n_val / n_total - 0.1) < 0.02


def test_group_split_zero_val_ratio():
    df = _make_df()
    train_df, val_df = DistillTrainer._group_split(df, val_ratio=0.0, seed=42)
    assert len(val_df) == 0
    assert len(train_df) == len(df)


def test_group_split_is_deterministic():
    df = _make_df()
    t1, v1 = DistillTrainer._group_split(df, val_ratio=0.2, seed=42)
    t2, v2 = DistillTrainer._group_split(df, val_ratio=0.2, seed=42)
    assert set(v1["query"]) == set(v2["query"])
