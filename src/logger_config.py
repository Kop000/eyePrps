import logging
import os
from result_paths import get_default_log_filename, get_run_output_dir

# One task -> one run directory under data/results.
LOG_DIR = get_run_output_dir("logs")
LOG_FILE = os.environ.get("LOG_FILE", get_default_log_filename())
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
