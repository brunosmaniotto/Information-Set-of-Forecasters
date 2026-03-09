"""Tests for logging utilities."""

import logging


from Code.Utils.logging import LogContext, get_logger, set_all_seeds, setup_logger


class TestSetupLogger:
    """Tests for setup_logger."""

    def test_creates_logger(self):
        """Creates a logger with correct name."""
        logger = setup_logger("test_logger_1")
        assert logger.name == "test_logger_1"
        assert logger.level == logging.INFO

    def test_custom_level(self):
        """Respects custom log level."""
        logger = setup_logger("test_logger_2", level=logging.DEBUG)
        assert logger.level == logging.DEBUG

    def test_file_handler(self, tmp_path):
        """Creates file handler when log_file specified."""
        log_file = tmp_path / "test.log"
        logger = setup_logger("test_logger_3", log_file=log_file)
        logger.info("Test message")
        assert log_file.exists()
        content = log_file.read_text()
        assert "Test message" in content

    def test_no_duplicate_handlers(self):
        """Calling setup_logger twice doesn't duplicate handlers."""
        logger1 = setup_logger("test_logger_4")
        handler_count = len(logger1.handlers)
        logger2 = setup_logger("test_logger_4")
        assert logger1 is logger2
        assert len(logger2.handlers) == handler_count


class TestGetLogger:
    """Tests for get_logger."""

    def test_gets_existing(self):
        """Returns existing logger."""
        original = setup_logger("test_logger_5")
        retrieved = get_logger("test_logger_5")
        assert original is retrieved

    def test_creates_new(self):
        """Creates new logger if doesn't exist."""
        logger = get_logger("new_logger_test")
        assert logger is not None
        assert logger.name == "new_logger_test"


class TestSetAllSeeds:
    """Tests for set_all_seeds."""

    def test_numpy_reproducibility(self):
        """Setting seed produces reproducible numpy results."""
        import numpy as np

        set_all_seeds(42)
        a1 = np.random.rand(5)
        set_all_seeds(42)
        a2 = np.random.rand(5)
        np.testing.assert_array_equal(a1, a2)

    def test_different_seeds_different_results(self):
        """Different seeds produce different results."""
        import numpy as np

        set_all_seeds(42)
        a1 = np.random.rand(5)
        set_all_seeds(123)
        a2 = np.random.rand(5)
        assert not np.allclose(a1, a2)


class TestLogContext:
    """Tests for LogContext context manager."""

    def test_logs_start_and_complete(self, capsys, tmp_path):
        """Logs start and completion messages."""
        log_file = tmp_path / "context_test.log"
        logger = setup_logger("context_test_file_1", level=logging.INFO, log_file=log_file)
        with LogContext(logger, "Test Task"):
            pass
        content = log_file.read_text()
        assert "Starting: Test Task" in content
        assert "Completed: Test Task" in content

    def test_logs_failure(self, tmp_path):
        """Logs failure message on exception."""
        log_file = tmp_path / "context_fail.log"
        logger = setup_logger("context_test_file_2", level=logging.INFO, log_file=log_file)
        try:
            with LogContext(logger, "Failing Task"):
                raise ValueError("Test error")
        except ValueError:
            pass
        content = log_file.read_text()
        assert "Starting: Failing Task" in content
        assert "Failed: Failing Task" in content
