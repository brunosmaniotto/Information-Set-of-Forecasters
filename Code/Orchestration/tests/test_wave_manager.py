"""Tests for wave manager."""

import pytest

from Code.Orchestration.wave_manager import WaveManager


class TestWaveManager:
    """Tests for WaveManager."""

    def test_wave_1_targets(self):
        """Wave 1 has no targets (benchmarks in separate module)."""
        wm = WaveManager()
        wave_1 = wm.get_wave_targets(1)
        assert len(wave_1) == 0  # Benchmarks now in Rationality_Benchmarks module

    def test_wave_2_targets(self):
        """Wave 2 has all 125 survey targets."""
        wm = WaveManager()
        wave_2 = wm.get_wave_targets(2)
        assert len(wave_2) == 125  # All survey targets

    def test_invalid_wave_raises(self):
        """Invalid wave number raises error."""
        wm = WaveManager()
        with pytest.raises(ValueError):
            wm.get_wave_targets(99)

    def test_mark_completed(self):
        """Can mark targets as completed."""
        wm = WaveManager()
        wm.mark_completed("michigan_1yr")
        assert "michigan_1yr" in wm._completed_targets

    def test_get_ready_targets(self):
        """Returns all targets that aren't completed or failed."""
        wm = WaveManager()
        ready = wm.get_ready_targets()
        assert len(ready) == 161  # 125 wave2 + 28 wave4 + 8 wave5

    def test_targets_requiring_benchmarks(self):
        """Can identify targets that need benchmark files."""
        wm = WaveManager()
        benchmark_targets = wm.get_targets_requiring_benchmarks()

        # Gap and private_info targets require benchmarks
        assert len(benchmark_targets) == 59
        for t in benchmark_targets:
            assert "gap" in t.name or "private_info" in t.name

    def test_progress_summary(self):
        """Progress summary is accurate."""
        wm = WaveManager()
        wm.mark_completed("michigan_1yr")
        wm.mark_failed("spf_1yr")

        summary = wm.get_progress_summary()
        assert summary["completed"] == 1
        assert summary["failed"] == 1
        assert summary["remaining"] == 159  # 161 total - 1 completed - 1 failed

    def test_is_wave_complete(self):
        """Wave completion check works."""
        wm = WaveManager()

        # Wave 1 is complete (empty)
        assert wm.is_wave_complete(1)

        # Wave 2 not complete
        assert not wm.is_wave_complete(2)

    def test_get_target(self):
        """Can retrieve target by name."""
        wm = WaveManager()
        target = wm.get_target("michigan_1yr")
        assert target.name == "michigan_1yr"
        assert target.section == 2

    def test_get_target_not_found(self):
        """Unknown target raises KeyError."""
        wm = WaveManager()
        with pytest.raises(KeyError):
            wm.get_target("nonexistent_target")

    def test_prioritize_targets(self):
        """Prioritization puts non-benchmark targets first."""
        wm = WaveManager()
        targets = wm.all_targets[:10]  # Mix of targets
        prioritized = wm.prioritize_targets(targets)

        # Non-benchmark targets should come first
        for i, t in enumerate(prioritized):
            if t.requires_benchmarks:
                # All remaining should also require benchmarks
                for t2 in prioritized[i:]:
                    assert t2.requires_benchmarks
                break
