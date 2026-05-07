import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(name="pdd", log_dir="logs"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        f"{log_dir}/app_{current_time}.log", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class TensorBoardLogger:
    def __init__(self, log_dir="logs/tb_runs"):
        _local_logger = logging.getLogger(__name__)
        try:
            from torch.utils.tensorboard import SummaryWriter

            current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = Path(log_dir) / current_time
            run_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(run_dir))
            _local_logger.info(f"TensorBoard initialized at {run_dir}")
        except ImportError:
            self.writer = None
            _local_logger.warning(
                "TensorBoard not installed. Please pip install tensorboard"
            )

    def log_scalars(self, metrics_dict, step):
        if self.writer:
            for k, v in metrics_dict.items():
                self.writer.add_scalar(k, v, step)

    def close(self):
        if self.writer:
            self.writer.close()
