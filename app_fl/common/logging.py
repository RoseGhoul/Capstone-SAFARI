import logging
import os
import sys
from app_fl.common.config import PROJECT_ROOT

LOG_DIR = os.path.join(PROJECT_ROOT, "app_fl", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "app_fl.log")

def get_fl_logger(name: str = "APP_FL") -> logging.Logger:
    """Returns a configured privacy-safe logger for the APP Federated Learning pipeline."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")

        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
