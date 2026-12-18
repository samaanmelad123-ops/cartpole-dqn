"""Structured logging and progress bar utilities for the CartPole DQN project."""

import logging
import sys

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - optional dependency fallback
    _tqdm = None

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def configure_logging(level=logging.INFO):
    """Configure the package logger once without propagating to the root logger."""
    pkg_logger = logging.getLogger("cartpole_dqn")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        pkg_logger.addHandler(handler)
    else:
        for handler in pkg_logger.handlers:
            handler.setLevel(level)
    pkg_logger.propagate = False
    return pkg_logger


def get_logger(name="cartpole_dqn"):
    """Return a child logger under `cartpole_dqn` with configured formatting."""
    configure_logging()
    if name == "cartpole_dqn" or name.startswith("cartpole_dqn."):
        return logging.getLogger(name)
    return logging.getLogger(f"cartpole_dqn.{name}")


def progress_bar(iterable, desc=None, total=None, disable=False, leave=True, **kwargs):
    """Wrap an iterable with tqdm when installed and enabled; otherwise return it unchanged."""
    if disable or _tqdm is None:
        return iterable
    return _tqdm(iterable, desc=desc, total=total, leave=leave, dynamic_ncols=True, **kwargs)
