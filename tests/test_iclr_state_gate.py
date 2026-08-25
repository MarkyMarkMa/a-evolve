from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agent_evolve.tools.iclr_state_gate import (
    FixtureClient,
    MulticaClient,
    OperationalError,
    build_report,
    main,
)


def _summary() -> dict:
    return {
        "schema_version": 1,
        "status": "passed",
        "smoke_pass": True,
        "formal_experiments_allowed": True,
        "wall_time_seconds": 300,
        "stop_reason": None,
        "limits": {
            "successful_api_calls": 4,
            "network_retries": 2,
            "solver_timeout_seconds": 90,
            "proposal_timeout_seconds": 180,
            "wall_time_seconds": 720,
        },
        "actual_counts": {
            "successful_api_calls": 4,
            "network_retries": 1,
            "gepa_unique_evaluator_executions": 2,
            "gepa_proposals": 1,
        },
        "baseline": {
            "solver_completed": True,
            "parser_success": True,
            "official_scorer_invoked": True,
            "is_equivalent_executed": True,
        },
        "best_candidate": {
            "component_keys": ["system_prompt"],
            "changed_from_seed": True,
        },
        "leakage": {
            "status": "PASS",
            "secret_values_absent_from_artifacts": True,
            "selected_sample_not_test_or_robustness": True,
            "selected_sample_not_index_12": True,
            "optimizer_context_excludes_reference_and_sealed_results": True,
            "candidate_excludes_exact_reference": True,
            "frozen_repositories_unchanged": True,
        },
        "usage_and_cost": {
            "provider_usage_present": True,
            "pricing_source_verified": True,
            "cost_usd": 1.25,
            "provider_usage_totals": {"input_tokens": 1000, "output_tokens": 300},
        },
    }


def _smoke_config() -> dict:
    return {
        "condition": "prompt-only",
        "max_successful_api_calls": 4,
        "max_network_retries": 2,
        "solver_timeout_seconds": 90,
        "proposal_timeout_seconds": 180,
        "wall_time_seconds": 720,
        "a_evolve_repo": "MarkyMarkMa/a-evolve-personal",
    }


def _formal_budget() -> dict:
    return {
        "formal_budget": {
            "repetitions": 3,
            "seeds": [20270825, 20270826, 20270827],
            "requests_per_condition": 50,
            "max_successful_api_calls": 450,
            "max_network_retries": 30,
            "solver_timeout_seconds": 90,
            "proposal_timeout_seconds": 180,
            "wall_time_seconds": 43200,
            "input_token_limit": 3_000_000,
            "output_token_limit": 1_000_000,
            "total_cost_limit_usd": 500,
            "index12_policy": "exclude index 12 uniformly from all conditions",
            "config_hash": "a" * 64,
            "frozen": True,
        }
    }


def _fixture() -> dict:
    attachments20 = {
        "stage3_smoke_summary.json": _summary(),
        "actual_run_config.json": _smoke_config(),
        "stage3_smoke_raw_redacted.jsonl": {},
        "timeout_records.jsonl": {},
        "prompt_change.diff": {},
        "leakage_check.md": {},
    }
    return {
        "iclr20": {
            "issue": {"status": "done", "metadata": {}, "attachments": []},
            "comments": [],
            "attachments": attachments20,
        },
        "iclr21": {
            "issue": {"status": "backlog", "metadata": {}, "attachments": []},
            "comments": [],
            "attachments": {"formal_budget.json": _formal_budget()},
        },
    }


def _write_fixture(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _check(report, check_id: str):
    return next(check for check in report.checks if check.check_id == check_id)


def test_complete_pass_returns_zero_and_allows_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = _write_fixture(tmp_path, _fixture())

    exit_code = main(["--fixture", str(fixture), "--json"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["overall"] == "PASS"
    assert output["allow_iclr21_start"] is True
    assert output["failure_reasons"] == []


def test_missing_smoke_pass_fails_with_explicit_reason(tmp_path: Path) -> None:
    data = _fixture()
    del data["iclr20"]["attachments"]["stage3_smoke_summary.json"]["smoke_pass"]

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR20.STATUS_SMOKE_PASS")
    assert result.status == "FAIL"
    assert "smoke_pass=true" in result.reason


def test_status_conflict_does_not_release_blocked_smoke(tmp_path: Path) -> None:
    data = _fixture()
    data["iclr20"]["issue"]["status"] = "blocked"

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR20.STATUS_SMOKE_PASS")
    assert result.status == "FAIL"
    assert report.allow_iclr21_start is False


def test_conflicting_smoke_pass_declarations_fail_closed(tmp_path: Path) -> None:
    data = _fixture()
    data["iclr20"]["comments"] = [
        {"id": "comment-1", "content": "smoke_pass=false", "attachments": []}
    ]

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR20.STATUS_SMOKE_PASS")
    assert result.status == "FAIL"
    assert result.actual["declarations"] == [False, True]


def test_missing_required_attachment_fails(tmp_path: Path) -> None:
    data = _fixture()
    del data["iclr20"]["attachments"]["prompt_change.diff"]

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR20.REQUIRED_ARTIFACTS")
    assert result.status == "FAIL"
    assert result.actual["prompt_diff"] == []


def test_leakage_fail_is_not_released(tmp_path: Path) -> None:
    data = _fixture()
    leakage = data["iclr20"]["attachments"]["stage3_smoke_summary.json"]["leakage"]
    leakage["status"] = "FAIL"
    leakage["optimizer_context_excludes_reference_and_sealed_results"] = False

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    assert _check(report, "ICLR20.LEAKAGE_PASS").status == "FAIL"
    assert _check(report, "ICLR20.SAFETY_BOUNDARIES").status == "FAIL"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("actual_counts", "successful_api_calls"), 5),
        (("actual_counts", "network_retries"), 3),
        (("limits", "solver_timeout_seconds"), 91),
        (("limits", "proposal_timeout_seconds"), 181),
        (("limits", "wall_time_seconds"), 721),
        (("wall_time_seconds",), 721),
    ],
)
def test_each_smoke_hard_budget_overrun_fails(tmp_path: Path, path: tuple[str, ...], value: int) -> None:
    data = _fixture()
    target = data["iclr20"]["attachments"]["stage3_smoke_summary.json"]
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR20.SMOKE_HARD_BUDGET")
    assert result.status == "FAIL"
    assert "hard-budget" in result.reason


def test_missing_formal_budget_field_fails_before_start(tmp_path: Path) -> None:
    data = _fixture()
    del data["iclr21"]["attachments"]["formal_budget.json"]["formal_budget"]["config_hash"]

    report = build_report(FixtureClient(_write_fixture(tmp_path, data)))

    result = _check(report, "ICLR21.FROZEN_FORMAL_BUDGET")
    assert result.status == "FAIL"
    assert result.actual["fields"]["config_hash"] is None
    assert report.allow_iclr21_start is False


def test_misstarted_iclr21_is_detected_and_enforced_to_backlog(tmp_path: Path) -> None:
    data = _fixture()
    data["iclr20"]["issue"]["status"] = "blocked"
    data["iclr21"]["issue"]["status"] = "in_progress"
    client = FixtureClient(_write_fixture(tmp_path, data))

    report = build_report(client, enforce=True)

    assert _check(report, "ICLR21.STATE_DEPENDENCY").status == "FAIL"
    assert client.enforced is True
    assert client.data["iclr21"]["issue"]["status"] == "backlog"
    assert report.enforced_actions == ["ICLR-21 reset to backlog with --no-start"]


def test_cli_read_failure_is_operational_error_exit_two() -> None:
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="permission denied")

    with pytest.raises(OperationalError, match="permission denied"):
        MulticaClient(runner=runner).get_issue("ICLR-20")


def test_invalid_fixture_returns_exit_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = tmp_path / "bad.json"
    fixture.write_text("not json", encoding="utf-8")

    exit_code = main(["--fixture", str(fixture), "--json"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert output["overall"] == "ERROR"
    assert output["allow_iclr21_start"] is False
