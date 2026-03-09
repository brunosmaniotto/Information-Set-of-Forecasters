"""Tests for I/O utilities."""


import numpy as np
import pandas as pd
import pytest

from Code.Utils.io import (
    ensure_dir,
    load_dataframe,
    load_json,
    load_pickle,
    save_dataframe,
    save_json,
    save_pickle,
)


class TestPickle:
    """Tests for pickle save/load."""

    def test_save_load_dict(self, tmp_path):
        """Save and load a dictionary."""
        data = {"a": 1, "b": [1, 2, 3], "c": np.array([1, 2, 3])}
        filepath = tmp_path / "test.pkl"
        save_pickle(data, filepath)
        loaded = load_pickle(filepath)
        assert loaded["a"] == 1
        assert loaded["b"] == [1, 2, 3]
        np.testing.assert_array_equal(loaded["c"], data["c"])

    def test_save_load_dataframe(self, tmp_path):
        """Save and load a DataFrame."""
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        filepath = tmp_path / "test.pkl"
        save_pickle(df, filepath)
        loaded = load_pickle(filepath)
        pd.testing.assert_frame_equal(loaded, df)

    def test_load_nonexistent(self, tmp_path):
        """Loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_pickle(tmp_path / "nonexistent.pkl")

    def test_creates_parent_dirs(self, tmp_path):
        """Save creates parent directories."""
        filepath = tmp_path / "a" / "b" / "c" / "test.pkl"
        save_pickle({"data": 1}, filepath)
        assert filepath.exists()


class TestJson:
    """Tests for JSON save/load."""

    def test_save_load_dict(self, tmp_path):
        """Save and load a dictionary."""
        data = {"name": "test", "values": [1, 2, 3]}
        filepath = tmp_path / "test.json"
        save_json(data, filepath)
        loaded = load_json(filepath)
        assert loaded == data

    def test_save_load_list(self, tmp_path):
        """Save and load a list."""
        data = [1, 2, 3, "four"]
        filepath = tmp_path / "test.json"
        save_json(data, filepath)
        loaded = load_json(filepath)
        assert loaded == data

    def test_load_nonexistent(self, tmp_path):
        """Loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_json(tmp_path / "nonexistent.json")

    def test_creates_parent_dirs(self, tmp_path):
        """Save creates parent directories."""
        filepath = tmp_path / "x" / "y" / "test.json"
        save_json({"data": 1}, filepath)
        assert filepath.exists()


class TestDataFrame:
    """Tests for DataFrame save/load."""

    def test_save_load_basic(self, tmp_path):
        """Save and load a basic DataFrame."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        filepath = tmp_path / "test.csv"
        save_dataframe(df, filepath, index=False)
        loaded = load_dataframe(filepath)
        pd.testing.assert_frame_equal(loaded, df)

    def test_load_nonexistent(self, tmp_path):
        """Loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_dataframe(tmp_path / "nonexistent.csv")


class TestEnsureDir:
    """Tests for ensure_dir."""

    def test_creates_nested_dirs(self, tmp_path):
        """Creates nested directories."""
        dirpath = tmp_path / "a" / "b" / "c"
        result = ensure_dir(dirpath)
        assert dirpath.exists()
        assert dirpath.is_dir()
        assert result == dirpath

    def test_existing_dir(self, tmp_path):
        """Works on existing directory."""
        result = ensure_dir(tmp_path)
        assert result == tmp_path
