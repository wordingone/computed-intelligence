"""Deterministic CPU-first ML/AI verification tools and planted-fault benchmarks."""

from computed_intelligence.file_audit import audit_python_file, audit_python_paths
from computed_intelligence.types import CheckReport, CheckStatus, Finding, SuiteReport

__all__ = [
    "CheckReport",
    "CheckStatus",
    "Finding",
    "SuiteReport",
    "__version__",
    "audit_python_file",
    "audit_python_paths",
]
__version__ = "0.1.0"
