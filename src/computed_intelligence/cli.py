"""Command-line interface (`ci-verify`) for computed-intelligence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from computed_intelligence.file_audit import audit_python_file, audit_python_paths
from computed_intelligence.hygiene import HygieneConfig, scan_repository
from computed_intelligence.types import CheckReport, SuiteReport


def _emit(report: CheckReport | SuiteReport, fmt: str) -> None:
    if fmt == "json":
        print(report.to_json())
    else:
        print(report.to_markdown())


def _cmd_audit(args: argparse.Namespace) -> int:
    targets = [Path(p) for p in args.paths]
    for target in targets:
        if not target.exists():
            print(f"error: path not found: {target}", file=sys.stderr)
            return 2
    ignore_codes = tuple(args.ignore_code or ())
    if len(targets) == 1 and targets[0].is_file():
        report = audit_python_file(targets[0], allow_exec=not args.static_only, ignore_codes=ignore_codes)
        _emit(report, args.format)
        return 0 if report.passed else 1
    suite = audit_python_paths(
        targets,
        allow_exec=not args.static_only,
        exclude_globs=tuple(args.exclude or ()),
        ignore_codes=ignore_codes,
    )
    if suite.summary["files_scanned"] == 0:
        print("error: no Python files matched", file=sys.stderr)
        return 2
    _emit(suite, args.format)
    return 0 if suite.passed else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    from benchmarks.catalog import run_benchmark

    suite = run_benchmark(args.cases or None)
    _emit(suite, args.format)
    return 0 if suite.passed else 1


def _cmd_list_cases(args: argparse.Namespace) -> int:
    from benchmarks.catalog import BENCHMARK_CASES

    rows = [
        {
            "case_id": c.case_id,
            "category": c.category,
            "title": c.title,
            "expected_red_codes": list(c.expected_red_codes),
        }
        for c in BENCHMARK_CASES
    ]
    if args.format == "json":
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            codes = ", ".join(r["expected_red_codes"])
            print(f"{r['case_id']} | {r['category']:12s} | {r['title']} [{codes}]")
    return 0


def _cmd_hygiene(args: argparse.Namespace) -> int:
    extra_terms: list[str] = []
    if args.blocked_terms_file:
        p = Path(args.blocked_terms_file)
        if not p.is_file():
            print(f"error: blocked terms file not found: {p}", file=sys.stderr)
            return 2
        extra_terms.extend(line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#"))
    cfg = HygieneConfig(
        root=Path(args.root),
        extra_blocked_terms=tuple(extra_terms),
        allow_paths=tuple(args.allow or ()),
    )
    report = scan_repository(cfg)
    _emit(report, args.format)
    return 0 if report.passed else 1


def _cmd_toy_task(args: argparse.Namespace) -> int:
    from computed_intelligence.verifiers.toy_task import (
        run_associative_recall_toy,
        run_causal_shift_toy,
        run_sparse_moe_toy,
    )

    runners = {
        "causal_shift": lambda: run_causal_shift_toy(seed=args.seed),
        "associative_recall": lambda: run_associative_recall_toy(seed=args.seed),
        "sparse_moe": lambda: run_sparse_moe_toy(seed=args.seed),
    }
    selected = list(runners.keys()) if args.task == "all" else [args.task]
    reports = [runners[name]() for name in selected]
    suite = SuiteReport(
        suite="toy-task-probes",
        reports=reports,
        summary={
            "tasks": len(reports),
            "passed": sum(1 for r in reports if r.passed),
            "seed": args.seed,
        },
    )
    _emit(suite, args.format)
    return 0 if suite.passed else 1


def _cmd_grade_review(args: argparse.Namespace) -> int:
    from benchmarks.catalog import grade_reviewer_predictions

    pred_path = Path(args.predictions)
    if not pred_path.is_file():
        print(f"error: predictions file not found: {pred_path}", file=sys.stderr)
        return 2
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    report = grade_reviewer_predictions(data, min_code_match_rate=args.min_code_match_rate)
    _emit(report, args.format)
    return 0 if report.passed else 1


def _cmd_eval_reviewer(args: argparse.Namespace) -> int:
    from benchmarks.reviewer_harness import ReviewerEndpointConfig, evaluate_reviewer

    api_key = args.api_key if args.api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    cfg = ReviewerEndpointConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    suite, predictions = evaluate_reviewer(
        cfg,
        mode=args.mode,
        case_ids=args.cases or None,
        min_code_match_rate=args.min_code_match_rate,
    )
    if args.out_predictions:
        out_path = Path(args.out_predictions)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(predictions, indent=2, sort_keys=True), encoding="utf-8")
    _emit(suite, args.format)
    # In compare mode, pass if the tool-assisted arm graduated (even when bare alone fails).
    final_passed = suite.reports[-1].passed if args.mode == "compare" else suite.passed
    return 0 if final_passed else 1


def _cmd_ab_bench(args: argparse.Namespace) -> int:
    from benchmarks.agent_ab import (
        HELDOUT_AB_TASKS,
        grade_agent_ab,
        grade_blind_ab_dir,
        make_subprocess_agent_runner,
        parse_runner_command,
        run_agent_ab,
        stage_blind_ab_suite,
        summarize_multi_seed_ab,
    )

    if args.list_tasks:
        tasks = [t for t in HELDOUT_AB_TASKS if args.difficulty == "all" or t.difficulty == args.difficulty]
        rows = [
            {
                "task_id": t.task_id,
                "difficulty": t.difficulty,
                "category": t.category,
                "source_group": t.source_group,
                "title": t.title,
                "expected_red_codes": list(t.expected_red_codes),
            }
            for t in tasks
        ]
        if args.format == "json":
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                codes = ", ".join(r["expected_red_codes"])
                print(f"{r['task_id']} | {r['difficulty']:4s} | {r['source_group']:23s} | {r['category']:19s} | {r['title']} [{codes}]")
        return 0

    if args.stage_out:
        manifest = stage_blind_ab_suite(Path(args.stage_out), seed=args.seed, difficulty=args.difficulty)
        if args.format == "json":
            print(json.dumps({"manifest": str(manifest), "seed": args.seed, "difficulty": args.difficulty}, indent=2))
        else:
            print(f"Staged blind A/B suite: {manifest}")
        return 0

    fmt = "markdown" if args.format == "text" else args.format
    if args.grade_blind:
        mpath = Path(args.grade_blind)
        if not mpath.is_file():
            print(f"error: manifest file not found: {mpath}", file=sys.stderr)
            return 2
        suite, payload = grade_blind_ab_dir(
            mpath,
            min_catch_lift=args.min_catch_lift,
            max_fp_rate=args.max_fp_rate,
            min_code_match_rate=args.min_code_match_rate,
        )
        if args.out_predictions:
            out_path = Path(args.out_predictions)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        _emit(suite, fmt)
        return 0 if suite.summary.get("proven_useful") else 1

    if args.run_cmd:
        runner = make_subprocess_agent_runner(parse_runner_command(args.run_cmd))
        suite, payload = run_agent_ab(
            runner,
            difficulty=args.difficulty,
            min_catch_lift=args.min_catch_lift,
            max_fp_rate=args.max_fp_rate,
            min_code_match_rate=args.min_code_match_rate,
        )
        if args.out_predictions:
            out_path = Path(args.out_predictions)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        _emit(suite, fmt)
        return 0 if suite.summary.get("proven_useful") else 1

    if args.grade_seeds:
        seed_suites = []
        for raw_m in args.grade_seeds:
            mpath = Path(raw_m)
            if not mpath.is_file():
                print(f"error: manifest file not found: {mpath}", file=sys.stderr)
                return 2
            raw = json.loads(mpath.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict) and "arms" in raw:
                suite, _ = grade_blind_ab_dir(
                    mpath,
                    min_catch_lift=args.min_catch_lift,
                    max_fp_rate=args.max_fp_rate,
                    min_code_match_rate=args.min_code_match_rate,
                )
            elif isinstance(raw, dict) and "without_repo" in raw and "with_repo" in raw:
                telem = raw.get("telemetry", {}) if isinstance(raw.get("telemetry"), dict) else {}
                suite = grade_agent_ab(
                    raw["without_repo"],
                    raw["with_repo"],
                    without_telemetry=telem.get("without_repo"),
                    with_telemetry=telem.get("with_repo"),
                    min_catch_lift=args.min_catch_lift,
                    max_fp_rate=args.max_fp_rate,
                    min_code_match_rate=args.min_code_match_rate,
                )
            else:
                print(f"error: unsupported seed input format: {mpath}", file=sys.stderr)
                return 2
            seed_suites.append(suite)
        multi = summarize_multi_seed_ab(
            seed_suites,
            min_catch_lift=args.min_catch_lift,
            max_fp_rate=args.max_fp_rate,
            min_code_match_rate=args.min_code_match_rate,
        )
        _emit(multi, fmt)
        return 0 if multi.summary.get("proven_useful") else 1

    if not args.grade:
        print("error: specify --list-tasks, --stage-out, --grade-blind, --grade-seeds, --run-cmd, or --grade", file=sys.stderr)
        return 2

    grade_path = Path(args.grade)
    if not grade_path.is_file():
        print(f"error: A/B predictions file not found: {grade_path}", file=sys.stderr)
        return 2

    data = json.loads(grade_path.read_text(encoding="utf-8-sig"))
    telem = data.get("telemetry", {}) if isinstance(data, dict) else {}
    suite = grade_agent_ab(
        data.get("without_repo", {}),
        data.get("with_repo", {}),
        difficulty=args.difficulty,
        without_telemetry=telem.get("without_repo"),
        with_telemetry=telem.get("with_repo"),
        min_catch_lift=args.min_catch_lift,
        max_fp_rate=args.max_fp_rate,
        min_code_match_rate=args.min_code_match_rate,
    )
    _emit(suite, fmt)
    return 0 if suite.summary.get("proven_useful") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ci-verify",
        description="Deterministic CPU-first ML/AI verification tools and planted-fault benchmarks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run deterministic ML and static AST verifiers on Python files or directories.")
    p_audit.add_argument("paths", nargs="+", help="One or more target Python files or directories (e.g. model.py or src/).")
    p_audit.add_argument("--static-only", action="store_true", help="Skip importing/executing files; run AST checks only.")
    p_audit.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Glob pattern (relative POSIX path or filename) to exclude when scanning directories.",
    )
    p_audit.add_argument(
        "--ignore-code",
        action="append",
        default=None,
        help="Defect code to suppress (repeatable, e.g. --ignore-code STALE_CACHE_KEY).",
    )
    p_audit.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_audit.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser("bench", help="Run paired red/green planted-fault benchmark suite.")
    p_bench.add_argument("--cases", nargs="*", help="Optional subset of case IDs (e.g. GF-01 TM-01).")
    p_bench.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_bench.set_defaults(func=_cmd_bench)

    p_list = sub.add_parser("list-cases", help="List all planted-fault benchmark cases.")
    p_list.add_argument("--format", choices=("text", "json"), default="text")
    p_list.set_defaults(func=_cmd_list_cases)

    p_hyg = sub.add_parser("hygiene", help="Scan a repository for local paths, session URLs, and blocked terms.")
    p_hyg.add_argument("root", nargs="?", default=".", help="Repository root to scan.")
    p_hyg.add_argument("--blocked-terms-file", help="Optional untracked file listing blocked terms (one per line).")
    p_hyg.add_argument("--allow", action="append", help="Relative POSIX path to exclude from scanning.")
    p_hyg.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_hyg.set_defaults(func=_cmd_hygiene)

    p_toy = sub.add_parser("toy-task", help="Run reference CPU ground-truth toy-task learning probes.")
    p_toy.add_argument("--task", choices=("all", "causal_shift", "associative_recall", "sparse_moe"), default="all")
    p_toy.add_argument("--seed", type=int, default=0)
    p_toy.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_toy.set_defaults(func=_cmd_toy_task)

    p_grade = sub.add_parser("grade-review", help="Grade a reviewer's JSON verdicts against the planted-fault benchmark.")
    p_grade.add_argument("predictions", help="Path to reviewer predictions JSON file.")
    p_grade.add_argument("--min-code-match-rate", type=float, default=0.90)
    p_grade.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_grade.set_defaults(func=_cmd_grade_review)

    p_eval = sub.add_parser(
        "eval-reviewer",
        help="Evaluate a local or remote OpenAI-compatible reviewer (bare vs. tool-assisted) on blind planted-fault cases.",
    )
    p_eval.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL (e.g. http://127.0.0.1:8080/v1).")
    p_eval.add_argument("--model", required=True, help="Model identifier served by the endpoint.")
    p_eval.add_argument("--api-key", default=None, help="Optional API key (defaults to OPENAI_API_KEY env var if set).")
    p_eval.add_argument("--mode", choices=("bare", "assisted", "compare"), default="compare")
    p_eval.add_argument("--cases", nargs="*", help="Optional subset of case IDs (e.g. GF-01 TM-01).")
    p_eval.add_argument("--temperature", type=float, default=0.0)
    p_eval.add_argument("--max-tokens", type=int, default=512)
    p_eval.add_argument("--timeout", type=float, default=120.0)
    p_eval.add_argument("--min-code-match-rate", type=float, default=0.90)
    p_eval.add_argument("--out-predictions", help="Optional output path to save raw predictions JSON.")
    p_eval.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_eval.set_defaults(func=_cmd_eval_reviewer)

    p_ab = sub.add_parser(
        "ab-bench",
        help="List, stage, run, or grade controlled without_repo vs. with_repo agent A/B benchmark predictions.",
    )
    p_ab.add_argument("--list-tasks", action="store_true", help="List held-out A/B tasks and exit.")
    p_ab.add_argument("--difficulty", choices=("all", "easy", "hard"), default="all", help="Subset A/B tasks by difficulty.")
    p_ab.add_argument("--stage-out", help="Stage anonymized shuffled blind workspaces and manifest.json to a directory.")
    p_ab.add_argument("--seed", type=int, default=0, help="Shuffle seed for --stage-out.")
    p_ab.add_argument("--grade-blind", help="Path to manifest.json from --stage-out to grade verdict.json replies.")
    p_ab.add_argument("--grade-seeds", nargs="+", help="Paths to multiple per-seed manifest.json files for spread scoring.")
    p_ab.add_argument("--run-cmd", help="Command template to invoke across staged workspaces (e.g. 'agent --dir {workspace}').")
    p_ab.add_argument("--out-predictions", help="Optional path to save graded predictions JSON.")
    p_ab.add_argument("--grade", help="Path to JSON containing without_repo and with_repo predictions.")
    p_ab.add_argument("--min-catch-lift", type=float, default=0.10)
    p_ab.add_argument("--max-fp-rate", type=float, default=0.0)
    p_ab.add_argument("--min-code-match-rate", type=float, default=0.80)
    p_ab.add_argument("--format", choices=("text", "markdown", "json"), default="markdown")
    p_ab.set_defaults(func=_cmd_ab_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
