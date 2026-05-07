import pandas as pd
import numpy as np

data_path = "data/distilled_data.csv"
print(f"Loading {data_path}...")
df = pd.read_csv(data_path)

# 核心修正：基于【Query】进行按组切分 (Group Split)
# 确保同一个搜索词下的所有商品候选列表，要么全部进训练集，要么全部进测试集！
unique_queries = df['query'].unique()
np.random.seed(42)
np.random.shuffle(unique_queries)

# 按 80/20 比例划分查询词
split_idx = int(len(unique_queries) * 0.8)
train_queries = set(unique_queries[:split_idx])

# 重新组装 DataFrame
train_df = df[df['query'].isin(train_queries)]
test_df = df[~df['query'].isin(train_queries)]

# 打乱训练集行顺序（可选，有助于训练SGD）
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print(f"Group Split Complete! Recovering true NDCG ranking environment:")
print(f"总计 Query 数量: {len(unique_queries)}")
print(f"Train set: {len(train_df)} samples (独立 Query 数: {len(train_queries)}) saved to data/train.csv")
print(f"Test set: {len(test_df)} samples (独立 Query 数: {len(unique_queries) - len(train_queries)}) saved to data/test.csv")
