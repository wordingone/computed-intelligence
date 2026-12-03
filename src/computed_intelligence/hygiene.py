"""Public repository privacy and path hygiene scanner.

Scans tracked or workspace text files for accidental leaks of local machine
paths, email addresses, AI session links, or operator-configured private terms
loaded strictly from environment variables or an external file (never tracked).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import time

from computed_intelligence.types import CheckReport, CheckStatus, Finding

# Built-in patterns that never belong in a public repository.
_DEFAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "WINDOWS_DRIVE_PATH",
        re.compile(r"(?<![A-Za-z0-9_:/\\])[A-Za-z]:[/\\](?:Users|Windows|Program Files|[A-Za-z0-9._-]+[/\\])"),
    ),
    (
        "UNIX_HOME_PATH",
        re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+/"),
    ),
    (
        "AI_SESSION_URL",
        re.compile(
            r"https?://(?:claude\.ai/code/session|chatgpt\.com/c/|gemini\.google\.com/app/)[A-Za-z0-9_/-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "PERSONAL_EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud|protonmail|naver|daum)\.[A-Za-z]{2,}\b", re.IGNORECASE),
    ),
)

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build"}
_BINARY_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".zip", ".gz", ".whl", ".so", ".dll", ".exe", ".bin"}


@dataclass(frozen=True)
class HygieneConfig:
    """Configuration for scanning a repository tree."""

    root: Path
    extra_blocked_terms: tuple[str, ...] = ()
    allow_paths: tuple[str, ...] = ()


def _iter_files(root: Path) -> list[Path]:
    """Return tracked files when inside a git repo, else walk non-ignored files."""
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return [root / line for line in proc.stdout.splitlines() if line.strip()]
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        out.append(path)
    return out


def scan_repository(config: HygieneConfig) -> CheckReport:
    """Scan a repository tree for local paths, session URLs, and blocked terms."""
    t0 = time.perf_counter()
    root = config.root.resolve()
    files = _iter_files(root)
    allow_set = {Path(p).as_posix() for p in config.allow_paths}
    extra_regexes: list[tuple[int, re.Pattern[str]]] = [
        (idx + 1, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE))
        for idx, term in enumerate(config.extra_blocked_terms)
        if term.strip()
    ]

    findings: list[Finding] = []
    scanned = 0
    for path in files:
        if not path.is_file() or path.suffix.lower() in _BINARY_EXTS:
            continue
        rel = path.relative_to(root).as_posix()
        if rel in allow_set:
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        scanned += 1
        text = raw.decode("utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for code, pat in _DEFAULT_PATTERNS:
                if pat.search(line):
                    findings.append(
                        Finding(
                            code=code,
                            severity="P0",
                            message=f"Matched forbidden public-repo pattern `{code}`.",
                            location=f"{rel}:{line_no}",
                        )
                    )
            for term_idx, pat in extra_regexes:
                if pat.search(line):
                    # Never echo the secret/private term itself in findings.
                    findings.append(
                        Finding(
                            code="BLOCKED_TERM",
                            severity="P0",
                            message=f"Matched blocked term #{term_idx}.",
                            location=f"{rel}:{line_no}",
                        )
                    )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    status = CheckStatus.PASS if not findings else CheckStatus.FAIL
    return CheckReport(
        name="hygiene",
        status=status,
        metrics={
            "files_scanned": scanned,
            "findings": len(findings),
            "extra_terms": len(extra_regexes),
        },
        findings=findings,
        duration_ms=duration_ms,
    )
