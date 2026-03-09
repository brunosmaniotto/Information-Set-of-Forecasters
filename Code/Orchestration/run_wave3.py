"""Master runner for Wave 3 analysis pipelines.

Coordinates all post-forecasting analysis:
- Interpretability (SHAP, permutation importance)
- Statistical tests (DM, MCS, SPA)
- Dynamics (TVP, memory, persistence)
- Break detection (Bai-Perron, Qu-Perron)
- Section-specific (CG tests, Private Info)

Usage:
    python -m Code.Orchestration.run_wave3 --all
    python -m Code.Orchestration.run_wave3 --pipeline interpretability
    python -m Code.Orchestration.run_wave3 --section 2
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from ..Utils.results import get_completed_targets, get_targets_by_section
from ..Utils.logging import setup_logger

logger = logging.getLogger(__name__)


def check_wave2_complete(results_dir: Path, min_targets: int = 10) -> bool:
    """Check if Wave 2 forecasting has completed.

    Args:
        results_dir: Path to Output/Forecasting.
        min_targets: Minimum number of completed targets required.

    Returns:
        True if enough targets completed.
    """
    completed = get_completed_targets(results_dir)

    if len(completed) < min_targets:
        logger.warning(
            f"Only {len(completed)} targets completed. "
            f"Need at least {min_targets} for Wave 3."
        )
        return False

    logger.info(f"Found {len(completed)} completed targets")
    return True


def run_pipeline(
    pipeline: str,
    targets: Optional[List[str]] = None,
    extra_args: Optional[List[str]] = None,
) -> bool:
    """Run a Wave 3 pipeline.

    Args:
        pipeline: Name of pipeline to run.
        targets: Optional list of targets. If None, runs --all.
        extra_args: Additional command line arguments.

    Returns:
        True if successful.
    """
    # Map pipeline names to module paths
    PIPELINE_MODULES = {
        "interpretability": "Code.Interpretability_Pipeline.run_interpretability",
        "statistical": "Code.Statistical_Pipeline.run_statistical",
        "dynamics": "Code.Dynamics_Pipeline.run_dynamics",
        "breaks": "Code.Break_Detection.run_breaks",
        "cg": "Code.Section_Specific.cg_tests.run_cg",
        "private_info": "Code.Section_Specific.private_info.run_private_info",
    }

    if pipeline not in PIPELINE_MODULES:
        logger.error(f"Unknown pipeline: {pipeline}")
        return False

    module = PIPELINE_MODULES[pipeline]

    # Build command
    cmd = [sys.executable, "-m", module]

    if targets:
        for target in targets:
            cmd.extend(["--target", target])
    else:
        cmd.append("--all")

    if extra_args:
        cmd.extend(extra_args)

    logger.info(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=False)
        return result.returncode == 0
    except Exception as e:
        logger.error(f"Pipeline {pipeline} failed: {e}")
        return False


def run_all_pipelines(
    results_dir: Path,
    output_base: Path,
    targets: Optional[List[str]] = None,
    skip_pipelines: Optional[List[str]] = None,
) -> dict:
    """Run all Wave 3 pipelines.

    Args:
        results_dir: Path to Output/Forecasting.
        output_base: Base path for Wave 3 outputs.
        targets: Optional list of targets. If None, runs all.
        skip_pipelines: Pipelines to skip.

    Returns:
        Summary of pipeline results.
    """
    skip = set(skip_pipelines or [])

    # Pipeline execution order
    PIPELINES = [
        ("interpretability", "Interpretability (SHAP, permutation)"),
        ("statistical", "Statistical tests (DM, MCS)"),
        ("dynamics", "Dynamics (TVP, memory)"),
        ("breaks", "Break detection"),
        ("cg", "CG tests (Section 3)"),
        ("private_info", "Private info tests (Section 4)"),
    ]

    results = {}

    for pipeline, description in PIPELINES:
        if pipeline in skip:
            logger.info(f"Skipping {pipeline}")
            results[pipeline] = "skipped"
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Running: {description}")
        logger.info(f"{'='*60}")

        try:
            success = run_pipeline(pipeline, targets=targets)
            results[pipeline] = "success" if success else "failed"
        except Exception as e:
            logger.error(f"Pipeline {pipeline} failed: {e}")
            results[pipeline] = f"error: {e}"

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run Wave 3 analysis pipelines"
    )
    parser.add_argument("--all", action="store_true",
                        help="Run all pipelines on all targets")
    parser.add_argument("--pipeline", type=str,
                        choices=["interpretability", "statistical", "dynamics",
                                 "breaks", "cg", "private_info"],
                        help="Run a specific pipeline")
    parser.add_argument("--target", type=str,
                        help="Run on a specific target")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5],
                        help="Run on all targets in a section")
    parser.add_argument("--skip", type=str, nargs="+",
                        help="Pipelines to skip")
    parser.add_argument("--check-only", action="store_true",
                        help="Only check Wave 2 completion status")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting",
                        help="Path to forecasting results")
    args = parser.parse_args()

    # Setup logging
    setup_logger("wave3")

    results_dir = Path(args.results_dir)

    logger.info("="*60)
    logger.info("WAVE 3: ANALYSIS PIPELINE")
    logger.info("="*60)

    # Check Wave 2 completion
    if not check_wave2_complete(results_dir):
        if args.check_only:
            return
        logger.warning("Proceeding anyway...")

    if args.check_only:
        # Print completion status
        completed = get_completed_targets(results_dir)
        logger.info(f"\nCompleted targets ({len(completed)}):")
        for t in completed:
            logger.info(f"  - {t}")
        return

    # Determine targets
    targets = None
    if args.target:
        targets = [args.target]
    elif args.section:
        targets = get_targets_by_section(results_dir, args.section)
        logger.info(f"Running on Section {args.section}: {len(targets)} targets")

    # Run single pipeline or all
    if args.pipeline:
        success = run_pipeline(args.pipeline, targets=targets)
        status = "SUCCESS" if success else "FAILED"
        logger.info(f"\nPipeline {args.pipeline}: {status}")
    elif args.all:
        results = run_all_pipelines(
            results_dir=results_dir,
            output_base=Path("Output"),
            targets=targets,
            skip_pipelines=args.skip,
        )

        logger.info("\n" + "="*60)
        logger.info("WAVE 3 COMPLETE")
        logger.info("="*60)
        for pipeline, status in results.items():
            logger.info(f"  {pipeline}: {status}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
