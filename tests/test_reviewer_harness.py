"""Tests for the blind local/cloud ML reviewer harness (bare vs. tool-assisted)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib import request as url_request

import pytest

from benchmarks import reviewer_harness
from benchmarks.catalog import BENCHMARK_CASES
from benchmarks.reviewer_harness import (
    BLIND_REVIEW_SNIPPETS,
    ReviewerEndpointConfig,
    evaluate_reviewer,
    parse_reviewer_response,
)
from computed_intelligence.cli import main


_FORBIDDEN_LEAK_TOKENS = (
    "red",
    "green",
    "bug",
    "buggy",
    "broken",
    "bypass",
    "collapsed",
    "fault",
    "leak",
    "freeze",
    "sycophant",
    "biased",
    "corrupt",
    "bad",
)


def test_blind_snippets_cover_all_cases_parse_cleanly_and_leak_no_labels() -> None:
    expected_keys = {f"{c.case_id}:{arm}" for c in BENCHMARK_CASES for arm in ("red", "green")}
    assert set(BLIND_REVIEW_SNIPPETS.keys()) == expected_keys

    for case in BENCHMARK_CASES:
        red_src = BLIND_REVIEW_SNIPPETS[f"{case.case_id}:red"]
        green_src = BLIND_REVIEW_SNIPPETS[f"{case.case_id}:green"]
        assert red_src.strip() != green_src.strip(), f"{case.case_id} red and green snippets must differ"

        for arm, src in (("red", red_src), ("green", green_src)):
            # Must be syntactically valid Python with no comment hints.
            ast.parse(src)
            assert "#" not in src, f"{case.case_id}:{arm} contains comment lines"

            words = set(re.findall(r"[a-z]+", src.lower()))
            leaked = sorted(words.intersection(_FORBIDDEN_LEAK_TOKENS))
            assert not leaked, f"{case.case_id}:{arm} leaked giveaway tokens: {leaked}"


def test_parse_reviewer_response_handles_think_blocks_fences_and_errors() -> None:
    raw = (
        "<think>Checking tensor rank of sin(rows + cols): rank is at most 2.</think>\n"
        "```json\n"
        '{"verdict": "fail", "codes": ["rank_collapse"], "reason": "Rank-2 trig initializer."}\n'
        "```"
    )
    parsed = parse_reviewer_response(raw)
    assert parsed["verdict"] == "FAIL"
    assert parsed["codes"] == ["RANK_COLLAPSE"]

    bad = parse_reviewer_response("I think this looks mostly okay.")
    assert bad["verdict"] == "PARSE_ERROR"
    assert bad["codes"] == []


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _install_mock_openai_urlopen(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Intercept `urllib.request.urlopen` in-process (zero TCP sockets required)."""
    seen_requests: list[dict[str, Any]] = []

    def fake_urlopen(req: url_request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        assert req.full_url.endswith("/chat/completions")
        payload = json.loads((req.data or b"{}").decode("utf-8"))
        seen_requests.append(
            {
                "url": req.full_url,
                "auth": req.get_header("Authorization"),
                "model": payload["model"],
                "timeout": timeout,
            }
        )
        user_msg = payload["messages"][-1]["content"]

        marker = "Deterministic verifier execution output:\n```json\n"
        if marker in user_msg:
            after = user_msg.split(marker, 1)[1]
            verifier_json = json.loads(after.split("\n```", 1)[0])
            if verifier_json["status"] == "FAIL":
                codes = [f["code"] for f in verifier_json["findings"]]
                reply = (
                    "<think>Verifier reported deterministic findings.</think>\n"
                    + json.dumps({"verdict": "FAIL", "codes": codes, "reason": "Caught via verifier."})
                )
            else:
                reply = json.dumps({"verdict": "PASS", "codes": [], "reason": "Verifier clean."})
        else:
            # Bare model sycophantically approves everything.
            reply = json.dumps({"verdict": "PASS", "codes": [], "reason": "Looks fine."})

        body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
        return _FakeHTTPResponse(body)

    monkeypatch.setattr(reviewer_harness.url_request, "urlopen", fake_urlopen)
    return seen_requests


def test_evaluate_reviewer_compare_mode_measures_tool_assisted_lift(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_mock_openai_urlopen(monkeypatch)
    cfg = ReviewerEndpointConfig(
        base_url="http://127.0.0.1:8080/v1",
        model="mock-local-27b",
        api_key="test-key",
        timeout_s=15.0,
    )
    suite, preds = evaluate_reviewer(cfg, mode="compare")
    assert suite.summary["bare_red_catch_rate"] == 0.0
    assert suite.summary["bare_graduated"] is False
    assert suite.summary["assisted_red_catch_rate"] == 1.0
    assert suite.summary["assisted_fp_rate"] == 0.0
    assert suite.summary["assisted_graduated"] is True
    assert suite.summary["red_catch_lift"] == 1.0
    assert len(preds["bare"]) == len(BENCHMARK_CASES) * 2
    assert len(preds["assisted"]) == len(BENCHMARK_CASES) * 2
    assert len(seen) == len(BENCHMARK_CASES) * 4
    assert seen[0]["auth"] == "Bearer test-key"


def test_cli_eval_reviewer_subset_and_predictions_dump(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    _install_mock_openai_urlopen(monkeypatch)
    out_file = tmp_path / "preds.json"
    rc = main(
        [
            "eval-reviewer",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            "mock-local-27b",
            "--mode",
            "compare",
            "--cases",
            "GF-01",
            "TM-01",
            "--out-predictions",
            str(out_file),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["assisted_graduated"] is True
    assert payload["summary"]["red_catch_lift"] == 1.0

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert set(saved["assisted"].keys()) == {"GF-01:red", "GF-01:green", "TM-01:red", "TM-01:green"}
