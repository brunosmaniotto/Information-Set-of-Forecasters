"""I/O utilities for saving and loading data."""

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def save_pickle(obj: Any, filepath: str | Path) -> None:
    """Save object to pickle file.

    Args:
        obj: Object to save.
        filepath: Path to save to.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filepath: str | Path) -> Any:
    """Load object from pickle file.

    Args:
        filepath: Path to load from.

    Returns:
        Loaded object.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    with open(filepath, "rb") as f:
        return pickle.load(f)


def save_json(obj: dict | list, filepath: str | Path, indent: int = 2) -> None:
    """Save object to JSON file.

    Args:
        obj: Dict or list to save.
        filepath: Path to save to.
        indent: JSON indentation level.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(obj, f, indent=indent, default=str)


def load_json(filepath: str | Path) -> dict | list:
    """Load object from JSON file.

    Args:
        filepath: Path to load from.

    Returns:
        Loaded dict or list.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    with open(filepath, "r") as f:
        return json.load(f)


def save_dataframe(df: pd.DataFrame, filepath: str | Path, **kwargs) -> None:
    """Save DataFrame to CSV.

    Args:
        df: DataFrame to save.
        filepath: Path to save to.
        **kwargs: Additional arguments for to_csv.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, **kwargs)


def load_dataframe(filepath: str | Path, **kwargs) -> pd.DataFrame:
    """Load DataFrame from CSV.

    Args:
        filepath: Path to load from.
        **kwargs: Additional arguments for read_csv.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    return pd.read_csv(filepath, **kwargs)


def ensure_dir(dirpath: str | Path) -> Path:
    """Ensure directory exists, creating if necessary.

    Args:
        dirpath: Directory path.

    Returns:
        Path object for the directory.
    """
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    return dirpath
