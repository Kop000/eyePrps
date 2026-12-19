import logging
import os

# One task -> one log file (overwrite each run).
LOG_DIR = "./data/log"
LOG_FILE = os.environ.get("LOG_FILE", "logfile_current.log")
os.makedirs(LOG_DIR, exist_ok=True)

# Python 3.7 does not support logging.basicConfig(..., force=True).
# Clear existing root handlers manually so repeated imports still reset logging.
root_logger = logging.getLogger()
for handler in list(root_logger.handlers):
    root_logger.removeHandler(handler)
    try:
        handler.close()
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, LOG_FILE), mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("global_logger")
logger.setLevel(logging.INFO)
