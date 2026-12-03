"""Red-before-green tests for the public privacy and path hygiene scanner."""

from __future__ import annotations

from pathlib import Path

from computed_intelligence.hygiene import HygieneConfig, scan_repository
from computed_intelligence.types import CheckStatus


def test_hygiene_catches_paths_urls_emails_and_blocked_terms_without_echoing_secret(tmp_path: Path) -> None:
    (tmp_path / "leak.txt").write_text(
        "\n".join(
            [
                "win = " + "C:\\" + "Users\\alice\\project\\file.py",
                "unix = " + "/home/" + "alice/secret/run.log",
                "url = https://" + "claude.ai/code/session_01ABC123",
                "mail = person@" + "gmail.com",
                "secret = topsecretcodename",
            ]
        ),
        encoding="utf-8",
    )
    report = scan_repository(HygieneConfig(root=tmp_path, extra_blocked_terms=("topsecretcodename",)))
    assert report.status == CheckStatus.FAIL
    codes = {f.code for f in report.findings}
    assert {"WINDOWS_DRIVE_PATH", "UNIX_HOME_PATH", "AI_SESSION_URL", "PERSONAL_EMAIL", "BLOCKED_TERM"} <= codes
    # Must never echo the secret term itself in output.
    assert "topsecretcodename" not in report.to_json()
    assert "topsecretcodename" not in report.to_markdown()


def test_hygiene_passes_on_clean_tree_and_this_repository(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("x = 1 + 2\n", encoding="utf-8")
    clean = scan_repository(HygieneConfig(root=tmp_path))
    assert clean.passed
    assert not clean.findings

    repo_root = Path(__file__).resolve().parents[1]
    self_report = scan_repository(
        HygieneConfig(root=repo_root, allow_paths=("tests/test_hygiene.py",))
    )
    assert self_report.passed, self_report.to_markdown()
