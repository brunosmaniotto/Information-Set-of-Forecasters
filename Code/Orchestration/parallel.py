"""Parallel execution utilities.

Manages parallel execution of models and targets.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Any

from ..Utils.logging import get_logger

logger = get_logger("parallel")


def run_parallel(
    func: Callable,
    items: List[Any],
    max_workers: int = 4,
    use_threads: bool = False,
    description: str = "tasks",
    show_progress: bool = True,
) -> Dict[Any, Any]:
    """Run function on items in parallel.

    Args:
        func: Function to apply (must take single item as argument).
        items: List of items to process.
        max_workers: Maximum parallel workers.
        use_threads: Use threads instead of processes.
        description: Description for logging.
        show_progress: Whether to log progress.

    Returns:
        Dictionary mapping items to results.
    """
    results = {}
    failed = []

    executor_class = ThreadPoolExecutor if use_threads else ProcessPoolExecutor

    with executor_class(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_item = {
            executor.submit(func, item): item for item in items
        }

        # Process completed tasks
        for future in as_completed(future_to_item):
            item = future_to_item[future]
            try:
                result = future.result()
                results[item] = result
                if show_progress:
                    logger.info(f"Completed: {item} ({len(results)}/{len(items)})")
            except Exception as e:
                failed.append((item, str(e)))
                if show_progress:
                    logger.error(f"Failed: {item} - {e}")

    if failed:
        logger.warning(f"{len(failed)} {description} failed")

    return results


def batch_items(items: List[Any], batch_size: int) -> List[List[Any]]:
    """Split items into batches.

    Args:
        items: List of items.
        batch_size: Size of each batch.

    Returns:
        List of batches.
    """
    return [
        items[i:i + batch_size]
        for i in range(0, len(items), batch_size)
    ]


class ParallelExecutor:
    """Manages parallel execution with progress tracking."""

    def __init__(
        self,
        max_workers: int = 4,
        use_threads: bool = False,
    ):
        """Initialize parallel executor.

        Args:
            max_workers: Maximum parallel workers.
            use_threads: Use threads instead of processes.
        """
        self.max_workers = max_workers
        self.use_threads = use_threads
        self._completed = 0
        self._total = 0
        self._failed = []

    def map(
        self,
        func: Callable,
        items: List[Any],
        description: str = "items",
    ) -> List[Any]:
        """Apply function to items in parallel.

        Args:
            func: Function to apply.
            items: Items to process.
            description: Description for logging.

        Returns:
            List of results in same order as items.
        """
        self._total = len(items)
        self._completed = 0
        self._failed = []

        results = {}
        executor_class = ThreadPoolExecutor if self.use_threads else ProcessPoolExecutor

        with executor_class(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(func, item): idx
                for idx, item in enumerate(items)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                    self._completed += 1
                except Exception as e:
                    self._failed.append((idx, str(e)))
                    results[idx] = None

        # Return results in order
        return [results[i] for i in range(len(items))]

    @property
    def progress(self) -> float:
        """Get completion progress (0-1)."""
        if self._total == 0:
            return 1.0
        return self._completed / self._total

    @property
    def n_failed(self) -> int:
        """Get number of failed items."""
        return len(self._failed)


def run_with_timeout(
    func: Callable,
    args: tuple = (),
    kwargs: dict = None,
    timeout: float = 600,
) -> Any:
    """Run function with timeout.

    Args:
        func: Function to run.
        args: Positional arguments.
        kwargs: Keyword arguments.
        timeout: Timeout in seconds.

    Returns:
        Function result.

    Raises:
        TimeoutError: If function exceeds timeout.
    """
    if kwargs is None:
        kwargs = {}

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except Exception as e:
            raise TimeoutError(f"Function timed out after {timeout}s") from e
