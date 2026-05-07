import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from src.utils.logger import setup_logger, TensorBoardLogger
from src.utils.config import ConfigDict
from src.data.dataset import DistillDataset, DistillCollator
from src.models.loss import DistillationLoss
from src.evaluate import compute_grouped_ndcg

logger = setup_logger(__name__)


class DistillTrainer:
    """生产级知识蒸馏训练器 (支持 AMP 加速、验证集监控和按验证指标选 best)"""

    def __init__(self, config: ConfigDict):
        self.config = config
        self.output_dir = Path(config.data.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.num_epochs = config.training.num_epochs
        self.batch_size = config.training.batch_size
        self.use_amp = getattr(config.training, "use_amp", False)
        self.val_ndcg_k = getattr(config.training, "val_ndcg_k", 10)

        # 设备设置
        device_str = getattr(config.training, "device", "auto")
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        # AMP dtype 决策:bf16 不需要 GradScaler,fp16 需要
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16
        self.amp_enabled = self.use_amp and self.device.type == "cuda"
        self.use_scaler = self.amp_enabled and self.amp_dtype == torch.float16

        logger.info(
            f"Trainer device: {self.device} | AMP: {self.amp_enabled} "
            f"| dtype: {self.amp_dtype} | scaler: {self.use_scaler}"
        )

        # TensorBoard 初始化
        self.tb_logger = TensorBoardLogger()

        # 模型加载
        model_name = config.model.name_or_path
        logger.info(f"Loading Student Model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1
        ).to(self.device)

        # ---------- 数据:按 query 分组切 train/val ----------
        val_ratio = getattr(config.training, "val_ratio", 0.1)
        val_seed = getattr(config.training, "val_seed", 42)
        train_df, val_df = self._group_split(
            pd.read_csv(config.data.train_path), val_ratio=val_ratio, seed=val_seed
        )
        logger.info(
            f"Split -> train rows: {len(train_df)} "
            f"(queries: {train_df['query'].nunique()}) | "
            f"val rows: {len(val_df)} (queries: {val_df['query'].nunique()})"
        )

        self.train_dataset = DistillDataset(
            train_df, self.tokenizer, config.data.max_length
        )
        self.val_dataset = DistillDataset(
            val_df, self.tokenizer, config.data.max_length
        )

        pin_memory = self.device.type == "cuda"
        collator = DistillCollator(self.tokenizer)
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=pin_memory,
            collate_fn=collator,
        )
        self.val_dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
            collate_fn=collator,
        )

        # 优化器
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": config.training.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=config.training.learning_rate
        )

        # 调度器
        self.total_steps = len(self.dataloader) * self.num_epochs
        warmup_steps = int(self.total_steps * config.training.warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=self.total_steps
        )

        # 损失函数
        self.criterion = DistillationLoss(
            alpha=config.training.alpha,
            temperature=config.training.temperature,
        )

        # 只有 CUDA + fp16 才需要 GradScaler;bf16 / CPU 一律走普通 backward
        self.scaler = torch.amp.GradScaler("cuda") if self.use_scaler else None

    @staticmethod
    def _group_split(df: pd.DataFrame, val_ratio: float, seed: int):
        """按 query 分组切分,保证同一 query 的候选全部落在同一侧。"""
        if val_ratio <= 0:
            return df.reset_index(drop=True), df.iloc[0:0].reset_index(drop=True)

        unique_queries = df["query"].unique()
        rng = np.random.RandomState(seed)
        rng.shuffle(unique_queries)

        n_val = max(1, int(len(unique_queries) * val_ratio))
        val_queries = set(unique_queries[:n_val])

        val_df = df[df["query"].isin(val_queries)].reset_index(drop=True)
        train_df = df[~df["query"].isin(val_queries)].reset_index(drop=True)
        return train_df, val_df

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        )

    def _backward_and_step(self, loss: torch.Tensor):
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
        self.scheduler.step()

    @torch.no_grad()
    def _evaluate_val(self) -> dict:
        """在验证集上跑一遍,返回 val_loss 和按 query 分组的 NDCG@K。"""
        if len(self.val_dataset) == 0:
            return {"val_loss": float("nan"), "val_ndcg": float("nan")}

        self.model.eval()
        all_scores = []
        losses = []

        for batch in self.val_dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            hard_labels = batch["hard_label"].to(self.device)
            soft_labels = batch["soft_label"].to(self.device)

            with self._autocast():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                student_logits = outputs.logits.squeeze(-1)
                loss_dict = self.criterion(student_logits, hard_labels, soft_labels)

            losses.append(loss_dict["loss"].item())
            scores = torch.sigmoid(student_logits.float()).detach().cpu().numpy()
            all_scores.append(scores)

        self.model.train()

        eval_df = self.val_dataset.df.copy()
        eval_df["pred_score"] = np.concatenate(all_scores, axis=0)
        ndcg = compute_grouped_ndcg(
            eval_df,
            score_col="pred_score",
            label_col="hard_label",
            group_col="query",
            k=self.val_ndcg_k,
        )
        return {"val_loss": float(np.mean(losses)), "val_ndcg": float(ndcg)}

    def train(self):
        logger.info(f"Starting Training | Total Steps: {self.total_steps}")
        best_ndcg = -float("inf")
        global_step = 0

        for epoch in range(self.num_epochs):
            self.model.train()
            epoch_losses = []
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch + 1}/{self.num_epochs}")

            for step, batch in enumerate(pbar):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                hard_labels = batch["hard_label"].to(self.device)
                soft_labels = batch["soft_label"].to(self.device)

                self.optimizer.zero_grad()

                with self._autocast():
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    student_logits = outputs.logits.squeeze(-1)
                    loss_dict = self.criterion(student_logits, hard_labels, soft_labels)
                    loss = loss_dict["loss"]

                self._backward_and_step(loss)

                epoch_losses.append(loss.item())
                if global_step % self.config.training.log_steps == 0:
                    lr = self.scheduler.get_last_lr()[0]
                    self.tb_logger.log_scalars({
                        "train/loss": loss.item(),
                        "train/bce_loss": loss_dict["bce_loss"].item(),
                        "train/kl_loss": loss_dict["kl_loss"].item(),
                        "train/lr": lr,
                    }, global_step)

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                })
                global_step += 1

            avg_train_loss = float(np.mean(epoch_losses))
            val_metrics = self._evaluate_val()
            logger.info(
                f"Epoch {epoch + 1} | train_loss={avg_train_loss:.4f} "
                f"| val_loss={val_metrics['val_loss']:.4f} "
                f"| val_ndcg@{self.val_ndcg_k}={val_metrics['val_ndcg']:.4f}"
            )
            self.tb_logger.log_scalars({
                "epoch/train_loss": avg_train_loss,
                "epoch/val_loss": val_metrics["val_loss"],
                f"epoch/val_ndcg@{self.val_ndcg_k}": val_metrics["val_ndcg"],
            }, epoch)

            if val_metrics["val_ndcg"] > best_ndcg:
                best_ndcg = val_metrics["val_ndcg"]
                self._save_model("best")
                logger.info(
                    f"New best model saved | val_ndcg@{self.val_ndcg_k}={best_ndcg:.4f}"
                )

        self._save_model("final")
        self.tb_logger.close()
        logger.info(
            f"Training Complete! Best val_ndcg@{self.val_ndcg_k}={best_ndcg:.4f}"
        )

    def _save_model(self, tag: str):
        save_path = self.output_dir / tag
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
