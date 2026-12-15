"""Reproducible, opt-in benchmarks for baseline and AEI prioritization."""

from app.benchmarking.config import (
    BenchmarkCandidate,
    BenchmarkConfig,
    BenchmarkDataSplit,
    BenchmarkSplitConfig,
    create_data_split,
)
from app.benchmarking.runner import (
    BenchmarkComparisonResult,
    BenchmarkHoldoutMeasurement,
    BenchmarkTrialMeasurement,
    run_benchmark_comparison,
)

__all__ = [
    "BenchmarkCandidate",
    "BenchmarkComparisonResult",
    "BenchmarkConfig",
    "BenchmarkDataSplit",
    "BenchmarkHoldoutMeasurement",
    "BenchmarkSplitConfig",
    "BenchmarkTrialMeasurement",
    "create_data_split",
    "run_benchmark_comparison",
]
