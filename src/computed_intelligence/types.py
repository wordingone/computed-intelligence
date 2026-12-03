"""Core report structures for deterministic ML verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from typing import Any


class CheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"


@dataclass(frozen=True)
class Finding:
    """One concrete, evidence-backed defect or measurement."""

    code: str
    severity: str  # "P0" | "P1" | "INFO"
    message: str
    location: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckReport:
    """Result of one deterministic verifier run."""

    name: str
    status: CheckStatus
    metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    duration_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status == CheckStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "duration_ms": round(self.duration_ms, 3),
            "metrics": self.metrics,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        lines = [f"### `{self.name}` — **{self.status.value}** ({self.duration_ms:.1f} ms)"]
        if self.metrics:
            metric_str = ", ".join(f"`{k}={v}`" for k, v in sorted(self.metrics.items()))
            lines.append(f"- Metrics: {metric_str}")
        if self.findings:
            for f in self.findings:
                loc = f" (`{f.location}`)" if f.location else ""
                lines.append(f"- **[{f.severity}] `{f.code}`**{loc}: {f.message}")
        else:
            lines.append("- Findings: none")
        return "\n".join(lines)


@dataclass
class SuiteReport:
    """Aggregated result of a suite of checks or benchmark cases."""

    suite: str
    reports: list[CheckReport] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.reports) and bool(self.reports)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "passed": self.passed,
            "summary": self.summary,
            "reports": [r.to_dict() for r in self.reports],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [f"## Suite `{self.suite}` — **{verdict}**"]
        if self.summary:
            lines.append("")
            for k, v in sorted(self.summary.items()):
                lines.append(f"- **{k}:** `{v}`")
        lines.append("")
        for r in self.reports:
            lines.append(r.to_markdown())
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
