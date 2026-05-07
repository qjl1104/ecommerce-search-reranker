from typing import Union

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class DistillDataset(Dataset):
    """蒸馏训练数据集,包含 query-title 对及其硬标签和软标签。

    data 参数同时支持 CSV 路径或已就绪的 pandas DataFrame,方便外部做
    train/val 切分后再分别构造 Dataset。

    __getitem__ 不做 padding,统一由 DistillCollator 在 batch 内动态 padding,
    避免固定 max_length 带来的算力浪费。
    """

    def __init__(
        self,
        data: Union[str, pd.DataFrame],
        tokenizer: AutoTokenizer,
        max_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        if isinstance(data, str):
            df = pd.read_csv(data)
            source = data
        else:
            df = data.copy()
            source = "<DataFrame>"

        required_cols = {"query", "product_title", "hard_label", "soft_label"}
        assert required_cols.issubset(df.columns), (
            f"数据集缺少必要列: {required_cols - set(df.columns)}"
        )

        before = len(df)
        df = df[df["soft_label"] >= 0]
        # 文本列必须是非空字符串,防止 tokenizer 在 NaN / 空串上炸
        df = df[df["query"].apply(lambda x: isinstance(x, str) and len(x) > 0)]
        df = df[df["product_title"].apply(lambda x: isinstance(x, str) and len(x) > 0)]
        df = df.reset_index(drop=True)
        dropped = before - len(df)
        if dropped > 0:
            logger.info(f"Dropped {dropped} rows with invalid soft_label / empty text")
        self.df = df

        self.queries = df["query"].tolist()
        self.titles = df["product_title"].tolist()
        self.hard_labels = df["hard_label"].values.astype(np.float32)
        self.soft_labels = df["soft_label"].values.astype(np.float32)

        logger.info(f"Loaded DistillDataset with {len(self)} samples from {source}")

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.queries[idx],
            self.titles[idx],
            max_length=self.max_length,
            truncation=True,
            padding=False,
        )
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "hard_label": float(self.hard_labels[idx]),
            "soft_label": float(self.soft_labels[idx]),
        }


class DistillCollator:
    """在 batch 内动态 padding,比固定 max_length padding 快 1-3 倍。"""

    def __init__(self, tokenizer: AutoTokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict:
        batch = self.tokenizer.pad(
            {
                "input_ids": [f["input_ids"] for f in features],
                "attention_mask": [f["attention_mask"] for f in features],
            },
            return_tensors="pt",
        )
        batch["hard_label"] = torch.tensor(
            [f["hard_label"] for f in features], dtype=torch.float32
        )
        batch["soft_label"] = torch.tensor(
            [f["soft_label"] for f in features], dtype=torch.float32
        )
        return batch
