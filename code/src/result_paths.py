import os
import re
import sys
from datetime import datetime
from pathlib import Path


def _sanitize_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("._-") or "run"


def _default_log_basename() -> str:
    env_log_file = os.environ.get("LOG_FILE", "").strip()
    if env_log_file:
        return _sanitize_component(Path(env_log_file).stem)

    env_log_basename = os.environ.get("LOG_BASENAME", "").strip()
    if env_log_basename:
        return _sanitize_component(env_log_basename)

    script_name = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "experiment"
    return _sanitize_component(script_name)


RUN_TIMESTAMP = os.environ.get("RUN_TIMESTAMP") or datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_BASENAME = _default_log_basename()
RUN_NAME = f"{RUN_LOG_BASENAME}_{RUN_TIMESTAMP}"
RESULTS_ROOT = os.path.join(".", "data", "results")
RUN_OUTPUT_DIR = os.path.join(RESULTS_ROOT, RUN_NAME)


def get_results_root() -> str:
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    return RESULTS_ROOT


def get_run_name() -> str:
    return RUN_NAME


def get_run_output_dir(*parts: str, ensure: bool = True) -> str:
    path = os.path.join(RUN_OUTPUT_DIR, *parts) if parts else RUN_OUTPUT_DIR
    if ensure:
        os.makedirs(path, exist_ok=True)
    return path


def build_run_output_path(*parts: str, ensure_parent: bool = True) -> str:
    path = os.path.join(RUN_OUTPUT_DIR, *parts)
    if ensure_parent:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    return path


def get_default_log_filename() -> str:
    return f"{RUN_NAME}.log"
