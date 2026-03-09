"""Logging utilities for the pipeline."""

import logging
import sys
from pathlib import Path
from typing import Optional

# Global logger registry
_loggers: dict[str, logging.Logger] = {}


def setup_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
    console: bool = True,
) -> logging.Logger:
    """Set up a logger with file and console handlers.

    Args:
        name: Logger name.
        level: Logging level (default INFO).
        log_file: Optional path to log file.
        console: Whether to output to console.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if name in _loggers:
        return _loggers[name]

    logger.setLevel(level)
    logger.propagate = False

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get an existing logger or create a basic one.

    Args:
        name: Logger name.

    Returns:
        Logger instance.
    """
    if name in _loggers:
        return _loggers[name]
    return setup_logger(name)


def set_all_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    # Try to set other seeds if available
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


class LogContext:
    """Context manager for logging task progress."""

    def __init__(self, logger: logging.Logger, task_name: str):
        self.logger = logger
        self.task_name = task_name

    def __enter__(self):
        self.logger.info(f"Starting: {self.task_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.logger.info(f"Completed: {self.task_name}")
        else:
            self.logger.error(f"Failed: {self.task_name} - {exc_val}")
        return False


import threading
import time
from datetime import datetime
from typing import List

# Thread-safe file writing lock for progress logs
_progress_lock = threading.Lock()


class ProgressTracker:
    """Track progress of long-running pipeline jobs.

    Creates a progress log file that can be monitored with `tail -f`.

    Usage:
        tracker = ProgressTracker("pipeline_run", log_dir="Output/logs")

        # Start pipeline
        tracker.start_pipeline(n_targets=34, n_models=9)

        # Track targets
        tracker.start_target("michigan_1yr", target_idx=1, total_targets=34)
        tracker.start_model("ridge", model_idx=1, total_models=9)
        tracker.complete_model("ridge", rmse=0.85, time_sec=45.2)
        tracker.complete_target("michigan_1yr", n_models=9, best_rmse=0.72)

        # Finish
        tracker.complete_pipeline()

        # Monitor with: tail -f Output/logs/pipeline_run_progress.log
    """

    def __init__(
        self,
        name: str,
        log_dir: Optional[Path] = None,
        console: bool = True,
        file: bool = True,
    ):
        """Initialize progress tracker.

        Args:
            name: Name for this run (used in log filename).
            log_dir: Directory for log file. Defaults to current directory.
            console: Whether to print to console.
            file: Whether to write to file.
        """
        self.name = name
        self.console = console
        self.file = file
        self.start_time: Optional[float] = None

        # Progress counters
        self.total_targets = 0
        self.completed_targets = 0
        self.total_models_current = 0
        self.completed_models_current = 0

        # Set up log file
        if log_dir is None:
            log_dir = Path.cwd()
        self.log_dir = Path(log_dir)
        self.log_path = self.log_dir / f"{name}_progress.log"

        # Initialize log file
        if file:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'w') as f:
                f.write(f"# Progress log: {name}\n")
                f.write(f"# Started: {datetime.now().isoformat()}\n")
                f.write(f"# Monitor with: tail -f {self.log_path}\n")
                f.write("=" * 70 + "\n\n")

    def _write(self, msg: str, level: str = "INFO"):
        """Write message to log file and/or console."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] [{level:5}] {msg}"

        if self.console:
            print(formatted, flush=True)

        if self.file:
            with _progress_lock:
                with open(self.log_path, 'a') as f:
                    f.write(formatted + "\n")

    def _format_eta(self, elapsed: float, completed: int, total: int) -> str:
        """Calculate and format ETA."""
        if completed == 0 or total == 0:
            return "calculating..."

        rate = elapsed / completed
        remaining = (total - completed) * rate

        if remaining < 60:
            return f"{remaining:.0f}s"
        elif remaining < 3600:
            return f"{remaining/60:.1f}m"
        else:
            return f"{remaining/3600:.1f}h"

    def _format_elapsed(self, elapsed: float) -> str:
        """Format elapsed time."""
        if elapsed < 60:
            return f"{elapsed:.0f}s"
        elif elapsed < 3600:
            return f"{elapsed/60:.1f}m"
        else:
            return f"{elapsed/3600:.1f}h"

    def start_pipeline(
        self,
        n_targets: int,
        n_models: int,
        description: str = "",
    ):
        """Log pipeline start."""
        self.start_time = time.time()
        self.total_targets = n_targets
        self.completed_targets = 0

        self._write("=" * 60, "INFO")
        self._write(f"PIPELINE START: {self.name}", "INFO")
        if description:
            self._write(f"Description: {description}", "INFO")
        self._write(f"Targets: {n_targets}", "INFO")
        self._write(f"Models per target: {n_models}", "INFO")
        self._write(f"Total model runs: {n_targets * n_models}", "INFO")
        self._write("=" * 60, "INFO")

    def start_target(
        self,
        target_name: str,
        target_idx: int,
        total_targets: int,
    ):
        """Log target start."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        eta = self._format_eta(elapsed, target_idx - 1, total_targets)
        pct = ((target_idx - 1) / total_targets) * 100

        self._write("", "INFO")
        self._write("-" * 50, "INFO")
        self._write(
            f"TARGET {target_idx}/{total_targets} ({pct:.0f}%): {target_name} | ETA: {eta}",
            "START"
        )
        self.completed_models_current = 0

    def start_model(
        self,
        model_name: str,
        model_idx: int,
        total_models: int,
        target_name: str = "",
    ):
        """Log model start."""
        self.total_models_current = total_models
        self._write(
            f"  Model {model_idx}/{total_models}: {model_name}...",
            "MODEL"
        )

    def log_tuning_progress(
        self,
        model_name: str,
        trial: int,
        total_trials: int,
        best_score: Optional[float] = None,
    ):
        """Log Optuna tuning progress."""
        pct = (trial / total_trials) * 100
        score_str = f", best={best_score:.4f}" if best_score is not None else ""
        self._write(
            f"    Tuning {model_name}: {trial}/{total_trials} ({pct:.0f}%){score_str}",
            "TUNE"
        )

    def log_cv_fold(
        self,
        model_name: str,
        fold: int,
        total_folds: int,
        fold_score: Optional[float] = None,
    ):
        """Log CV fold completion."""
        score_str = f" RMSE={fold_score:.4f}" if fold_score is not None else ""
        self._write(
            f"    CV fold {fold}/{total_folds}{score_str}",
            "FOLD"
        )

    def complete_model(
        self,
        model_name: str,
        rmse: Optional[float] = None,
        time_sec: Optional[float] = None,
        status: str = "done",
    ):
        """Log model completion."""
        self.completed_models_current += 1

        parts = [f"  {model_name}:"]
        if rmse is not None:
            parts.append(f"RMSE={rmse:.4f}")
        if time_sec is not None:
            parts.append(f"({time_sec:.1f}s)")
        parts.append(f"[{status}]")

        self._write(" ".join(parts), "DONE")

    def skip_model(self, model_name: str, reason: str = "already done"):
        """Log model skip."""
        self._write(f"  {model_name}: skipped ({reason})", "SKIP")

    def fail_model(self, model_name: str, error: str):
        """Log model failure."""
        self._write(f"  {model_name}: FAILED - {error}", "ERROR")

    def complete_target(
        self,
        target_name: str,
        n_models: int,
        best_model: Optional[str] = None,
        best_rmse: Optional[float] = None,
    ):
        """Log target completion."""
        self.completed_targets += 1
        elapsed = time.time() - self.start_time if self.start_time else 0
        eta = self._format_eta(elapsed, self.completed_targets, self.total_targets)
        pct = (self.completed_targets / self.total_targets) * 100

        best_str = ""
        if best_model and best_rmse is not None:
            best_str = f" | Best: {best_model} (RMSE={best_rmse:.4f})"

        self._write(
            f"TARGET COMPLETE: {target_name} | {n_models} models{best_str}",
            "DONE"
        )
        self._write(
            f"Overall: {self.completed_targets}/{self.total_targets} ({pct:.0f}%) | "
            f"Elapsed: {self._format_elapsed(elapsed)} | ETA: {eta}",
            "PROG"
        )

    def complete_pipeline(
        self,
        total_models: Optional[int] = None,
        failed_targets: Optional[List[str]] = None,
    ):
        """Log pipeline completion."""
        elapsed = time.time() - self.start_time if self.start_time else 0

        self._write("", "INFO")
        self._write("=" * 60, "INFO")
        self._write("PIPELINE COMPLETE", "INFO")
        self._write(f"Targets: {self.completed_targets}/{self.total_targets}", "INFO")
        if total_models is not None:
            self._write(f"Total models run: {total_models}", "INFO")
        if failed_targets:
            self._write(f"Failed targets: {', '.join(failed_targets)}", "WARN")
        self._write(f"Total time: {self._format_elapsed(elapsed)}", "INFO")
        self._write("=" * 60, "INFO")

    def log_info(self, msg: str):
        """Log an info message."""
        self._write(msg, "INFO")

    def log_warning(self, msg: str):
        """Log a warning."""
        self._write(msg, "WARN")

    def log_error(self, msg: str):
        """Log an error."""
        self._write(msg, "ERROR")


# Global progress tracker instance
_global_tracker: Optional[ProgressTracker] = None


def get_progress_tracker() -> Optional[ProgressTracker]:
    """Get the global progress tracker."""
    return _global_tracker


def set_progress_tracker(tracker: ProgressTracker):
    """Set the global progress tracker."""
    global _global_tracker
    _global_tracker = tracker


def init_progress_tracker(
    name: str,
    log_dir: Optional[Path] = None,
    console: bool = True,
) -> ProgressTracker:
    """Initialize and set the global progress tracker.

    Args:
        name: Name for the run.
        log_dir: Directory for log file.
        console: Whether to print to console.

    Returns:
        The initialized tracker.
    """
    tracker = ProgressTracker(name, log_dir=log_dir, console=console)
    set_progress_tracker(tracker)
    return tracker
