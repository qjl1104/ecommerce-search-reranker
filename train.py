import os
import sys
import argparse

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')

from src.utils.config import get_config
from src.utils.logger import setup_logger
from src.training.trainer import DistillTrainer

logger = setup_logger("train_entry")


def parse_args():
    parser = argparse.ArgumentParser(description="知识蒸馏训练入口")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="覆盖 config 的 data.output_dir (用于 baseline / 多 run 对比)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info(f"Initializing Distillation Training | config={args.config}")
    try:
        config = get_config(args.config)
        if args.output_dir:
            config.data.output_dir = args.output_dir
            logger.info(f"output_dir overridden to: {args.output_dir}")
        logger.info(
            f"Project: {config.project.name} v{config.project.version} | "
            f"alpha={config.training.alpha} | T={config.training.temperature} | "
            f"epochs={config.training.num_epochs}"
        )

        trainer = DistillTrainer(config)
        trainer.train()

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
