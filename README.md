# E-commerce Search Reranker (Knowledge Distillation)

基于知识蒸馏训练的电商搜索相关性 **Cross-Encoder 重排模型**。

- **教师**: DeepSeek API(生成带 reasoning 的 0-1 相关性 soft label)
- **学生**: `BAAI/bge-reranker-base`(训练后得到小而快的 Cross-Encoder)
- **数据**: Amazon ESCI Shopping Queries Dataset (KDD Cup 2022)
- **部署**: FastAPI + Uvicorn/Gunicorn,`POST /api/v1/rerank` 返回排序结果

---

## Results

> 数据:Amazon ESCI Shopping Queries (US locale),按 query 分组采样 2000 queries(约 37.9k 行),DeepSeek-V4-flash 作教师生成 soft label,按 query 分组 80/20 切 train/test(1600 / 400 queries)。Trainer 再从 train 切 10% 作 val,按 val NDCG@10 选 best checkpoint。硬件:单卡 RTX 5080,bf16。

### 核心发现

1. **模型选型比蒸馏更重要**:在本任务上,22.7M 的 MiniLM-L6-v2(ms-marco 预训练,和 ESCI 同类任务)**全面碾压** 278M 的 BGE-reranker-base。选对 backbone 比抠蒸馏超参收益大一个量级。
2. **蒸馏增益与模型头顶空间成反比**:BGE 上蒸馏 +0.60pp N@1,MiniLM 上仅 +0.12pp —— MiniLM baseline 已经 saturate 到 0.962,蒸馏没有腾挪空间。
3. **NDCG 在不同 k 下差异巨大**:N@1(首位)和 N@10(前十)能相差 1 个点;电商搜索里**首位准确性(N@1)最关键**,因为用户一眼看到的是第 1 条。

### 全量模型对比(ESCI-US test,400 queries / 7689 rows)

| 模型 | 参数量 | AUC | **N@1** | N@3 | N@5 | N@10 |
|---|---:|---:|---:|---:|---:|---:|
| BGE zero-shot | 278M | 0.7793 | 0.9300 | 0.9287 | 0.9331 | 0.9405 |
| BGE baseline(α=1.0) | 278M | 0.8052 | 0.9457 | 0.9422 | 0.9425 | 0.9471 |
| BGE distilled(α=0.3, T=2.0) | 278M | 0.8033 | 0.9517 | 0.9462 | 0.9446 | 0.9494 |
| MiniLM zero-shot | **22.7M** | 0.7886 | 0.9478 | 0.9420 | 0.9405 | 0.9440 |
| MiniLM baseline(α=1.0) | **22.7M** | **0.8054** | 0.9620 | 0.9497 | 0.9499 | 0.9504 |
| **MiniLM distilled(α=0.3, T=2.0)** | **22.7M** | 0.8014 | **0.9633** | 0.9496 | 0.9491 | **0.9505** |

**关键对比:**
- **MiniLM distilled vs BGE distilled**:N@1 **+1.16pp**,参数量 **1/12.2**
- **Distillation gain(BGE)**:N@1 +0.60pp / N@3 +0.40pp / N@10 +0.23pp
- **Distillation gain(MiniLM)**:几乎 0(baseline 已饱和)

### 在线推理性能(RTX 5080,bf16,Uvicorn 单 worker)

| 模型(部署) | 候选数 | p50 | p95 | p99 | QPS @并发 8 |
|---|---:|---:|---:|---:|---:|
| BGE distilled(278M) | 16 | 89 ms | 131 ms | 136 ms | 80 |
| BGE distilled(278M) | 64 | 123 ms | 135 ms | 140 ms | 64 |
| **MiniLM distilled(22.7M)** | 16 | **62 ms** | **72 ms** | **79 ms** | **126** |
| **MiniLM distilled(22.7M)** | 64 | **93 ms** | **112 ms** | **124 ms** | **85** |

500 请求压测,0 失败。换 MiniLM 相比 BGE:**延迟 -30%,QPS +40%**。

### 蒸馏压缩比

| | 教师 DeepSeek-V4-flash | 学生 MiniLM-L6-v2(蒸馏后) |
|---|---|---|
| 参数量 | ~671B (MoE) | **22.7M**(约 **1/30000**) |
| 本地部署 | 不可 | 可(单 GPU,权重 ~87MB) |
| 单对 (query, item) 推理延迟 | 秒级 | ~**1.5 ms**(batch 摊销) |

---

## 流程总览

```
 ESCI 原始 CSV  ─────►  DeepSeek 批量标注  ─────►  distilled_data.csv
  (download_data)        (data_pipeline)             │
                                                      ▼
                                            按 query 分组 80/20 切分
                                                      │
                                                      ▼
                                            train.csv / test.csv
                                                      │
                                    trainer 内部再切 10% 作 val
                                                      ▼
                                    BCE(hard) + T²·KL(soft)  蒸馏训练
                                                      │
                                                      ▼
                                          output/distilled_model/best
                                                      │
                         ┌────────────────────────────┼────────────────────┐
                         ▼                            ▼                    ▼
                   evaluate.py                    FastAPI 服务           单元测试
              AUC / NDCG@10                /api/v1/rerank            pytest tests/
```

---

## 环境

```bash
# Python 3.10+ (建议 conda env)
pip install -r requirements.txt
```

`requirements.txt` 已包含:`torch`, `transformers`, `openai`, `fastapi`, `uvicorn`, `pandas`, `scikit-learn`, `datasets`, `tqdm`, `pyyaml`, `tensorboard`。GPU 建议 ≥ 8GB 显存(`BAAI/bge-reranker-base` fp16 推理约 500MB,训练约 3-4GB)。

---

## 端到端使用

### 1. 下载 ESCI 原始数据

```bash
python -m src.data.download_data --locale us
# --max_samples 5000 可先跑小样本验证
```

产出 `data/esci_train.csv`, `data/esci_test.csv`(含列:`query, product_title, esci_label, hard_label`)。

### 2. 用 DeepSeek 生成 soft label

```powershell
# 必填:API key 只走环境变量
$env:DEEPSEEK_API_KEY = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# 可选覆盖(否则读 configs/config.yaml 的 teacher 节)
# $env:DEEPSEEK_MODEL = "deepseek-v4-pro"        # 默认 deepseek-v4-flash
# $env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"

python -m src.data.data_pipeline --max_samples 5000 --concurrency 5
```

产出 `data/distilled_data.csv`,包含 `soft_label`(0-1)和 `reasoning`(CoT 解释)。支持**断点续传**:中断后重跑会自动跳过已完成的 index。

> **模型选择提示**:`deepseek-v4-flash` 标注 relevance 质量已经够用,单价约是 v4-pro 的 1/3。V4 默认开启思考模式,会显著放大 output token;本项目 prompt 已在 JSON 里显式要求 `reasoning` 字段(CoT),可以考虑在 `teacher.extra_body` 里关掉内置 thinking 以省钱。

### 3. 按 query 分组切训练/测试集

```bash
python scripts/split_data.py
```

产出 `data/train.csv`(80% queries)与 `data/test.csv`(20% queries)。**按 query 分组**保证同一 query 的候选不会跨集,避免 NDCG 泄漏。

### 4. 蒸馏训练

```bash
python train.py
```

- 配置文件:[configs/config.yaml](configs/config.yaml)
- **自动切 val**:在 `train.csv` 内部再按 query 切 10% 作验证集(`training.val_ratio`)
- **best 模型选择**:按 `val NDCG@10` 最大而不是训练 loss 最低
- AMP 自动决策:CUDA 支持 bf16 就用 bf16(无需 GradScaler),否则 fp16 + GradScaler
- TensorBoard 日志:`tensorboard --logdir logs/tb_runs`

产出:
- `output/distilled_model/best/`  — 验证集上最好的 checkpoint
- `output/distilled_model/final/` — 最后一个 epoch

### 5. 离线评测

```bash
python evaluate.py --model_path output/distilled_model/best \
                   --test_data data/test.csv \
                   --k 10
```

输出 **AUC** 和 **NDCG@10**。

### 6. 在线服务

**Windows 本地**:
```bat
scripts\run_server.bat
REM 多 worker: set WORKERS=2 && scripts\run_server.bat
```

**Docker** (Linux):
```bash
docker build -t pdd-reranker .
docker run -p 8000:8000 \
  -v $(pwd)/output:/app/output \
  -e WEB_CONCURRENCY=1 \
  pdd-reranker
```

注意模型权重**不进镜像**,通过 volume 挂载。每个 worker 会独立加载一份模型,`workers=N` 等于 N 倍显存占用。

---

## API 用法

```bash
curl -X POST http://localhost:8000/api/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "加绒加厚户外冲锋裤 男冬季",
    "items": [
      {"id": "A1", "title": "零下30度防风防水加厚羊羔绒冲锋裤"},
      {"id": "A2", "title": "夏季冰丝速干长裤"},
      {"id": "A3", "title": "纯棉加薄绒秋裤"}
    ]
  }'
```

响应(按 `score` 降序):
```json
{
  "query": "加绒加厚户外冲锋裤 男冬季",
  "ranked_items": [
    {"id": "A1", "title": "零下30度...", "score": 0.9423},
    {"id": "A3", "title": "纯棉加薄绒秋裤", "score": 0.3127},
    {"id": "A2", "title": "夏季冰丝速干长裤", "score": 0.0154}
  ],
  "latency_ms": 42.18
}
```

**安全上限**:单请求最多 512 个候选(超过返回 400),推理内部按 64 分 mini-batch 执行,避免一次性塞满显存。

健康检查:`GET /health`。

---

## 关键配置([configs/config.yaml](configs/config.yaml))

```yaml
model:
  name_or_path: "BAAI/bge-reranker-base"

training:
  batch_size: 64
  learning_rate: 2e-5
  num_epochs: 10
  alpha: 0.3            # hard BCE 占比,1-alpha 是蒸馏 KL
  temperature: 2.0      # 蒸馏温度
  use_amp: true
  val_ratio: 0.1        # train 内部划出的验证集比例
  val_ndcg_k: 10        # 用 val NDCG@K 选 best checkpoint

serve:
  model_path: "output/distilled_model/best"
```

---

## 蒸馏损失

```
L = α · BCE(σ(z_s), y_hard) + (1 - α) · T² · KL(P_t(T) || P_s(T))
```

二分类分布写成 `softmax([0, z/T])`,等价于 Bernoulli(`sigmoid(z/T)`)。`T²` 是标准 Hinton 梯度补偿。实现见 [src/models/loss.py](src/models/loss.py)。

---

## 项目结构

```
pdd/
├── configs/config.yaml            # 统一配置
├── src/
│   ├── data/
│   │   ├── download_data.py       # HuggingFace ESCI 下载+预处理
│   │   ├── data_pipeline.py       # DeepSeek API 批量标注(异步+断点续传)
│   │   └── dataset.py             # Dataset + 动态 padding Collator
│   ├── models/loss.py             # 蒸馏损失
│   ├── training/trainer.py        # 训练器(含 val 切分 + val NDCG 选 best)
│   ├── serve/api.py               # FastAPI 推理服务
│   ├── utils/{config,logger}.py
│   └── evaluate.py                # AUC / NDCG@K 评测
├── scripts/
│   ├── run_server.bat             # Windows 启动脚本
│   ├── split_data.py              # train/test group split
│   ├── test_real_case.py          # 人工 case 抽检
│   └── dev/debug_crash.py         # 调试脚本(非生产使用)
├── tests/                         # pytest 单元测试(loss / ndcg / split)
├── train.py                       # 训练入口
├── evaluate.py                    # 评测入口(薄 wrapper)
├── Dockerfile
└── requirements.txt
```

---

## 测试

```bash
pytest tests/ -v
# 16 passed
```

覆盖:
- `test_loss.py` — KL 在 teacher=student 时为 0、分歧时正值、α 端点行为、梯度可反传
- `test_eval_metrics.py` — DCG/NDCG 正确性、完美排序 NDCG=1、全零标签边界
- `test_group_split.py` — 切分无 query 泄漏、比例正确、确定性

---

## 常见坑

1. **Windows + HuggingFace 符号链接报错**:`download_data.py` 已 monkey-patch,把 symlink 改为 `shutil.copy2`。
2. **bf16 vs fp16**:trainer 自动探测,Ampere+ 用 bf16(无需 GradScaler),老卡回退到 fp16 + GradScaler。
3. **显存不足**:训练降 `batch_size` 或关 AMP;服务端请求候选数量通过 `INFERENCE_MINI_BATCH` 控制。
4. **`best` 模型在前几轮可能频繁刷新**:正常,NDCG 会在后期稳定。看 TensorBoard 的 `epoch/val_ndcg@10` 曲线。
5. **离线训练**:`train.py` 已设置 `TRANSFORMERS_OFFLINE=1`;首次需联网拉 `BAAI/bge-reranker-base`,之后会走本地缓存。
