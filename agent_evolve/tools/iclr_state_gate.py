"""Fail-closed ICLR-20/21 state and evidence gate."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ICLR20 = "ICLR-20"
ICLR21 = "ICLR-21"
STARTED_STATUSES = {"todo", "in_progress"}
SMOKE_SUCCESS_LIMIT = 4
SMOKE_RETRY_LIMIT = 2
SOLVER_TIMEOUT_LIMIT = 90
PROPOSAL_TIMEOUT_LIMIT = 180
WALL_TIME_LIMIT = 720


class OperationalError(RuntimeError):
    """Raised when live evidence cannot be read or parsed safely."""


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    status: str
    actual: Any
    expected: Any
    evidence: list[str]
    reason: str | None = None


@dataclass(frozen=True)
class IssueEvidence:
    issue: dict[str, Any]
    comments: list[dict[str, Any]]
    attachments: dict[str, Any]
    attachment_sources: dict[str, str]

    @property
    def filenames(self) -> set[str]:
        names = {
            item.get("filename", "")
            for item in _all_attachments(self.issue, self.comments)
            if item.get("filename")
        }
        names.update(self.attachments)
        return names


@dataclass(frozen=True)
class GateReport:
    overall: str
    allow_iclr21_start: bool
    failure_reasons: list[str]
    checks: list[CheckResult]
    read_at: str
    enforced_actions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "allow_iclr21_start": self.allow_iclr21_start,
            "failure_reasons": self.failure_reasons,
            "checks": [asdict(check) for check in self.checks],
            "read_at": self.read_at,
            "enforced_actions": self.enforced_actions,
        }


class MulticaClient:
    """Small subprocess adapter kept injectable for fixture tests."""

    def __init__(self, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None):
        self._runner = runner or subprocess.run

    def _json(self, args: Sequence[str]) -> Any:
        command = ["multica", *args, "--output", "json"]
        try:
            result = self._runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise OperationalError(f"failed to execute {' '.join(command)}: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown CLI error"
            raise OperationalError(f"{' '.join(command)} failed: {detail}")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise OperationalError(f"invalid JSON from {' '.join(command)}: {exc}") from exc

    def get_issue(self, identifier: str) -> dict[str, Any]:
        value = self._json(["issue", "get", identifier])
        if not isinstance(value, dict):
            raise OperationalError(f"{identifier} issue response is not an object")
        return value

    def get_comments(self, identifier: str) -> list[dict[str, Any]]:
        roots = self._json(
            ["issue", "comment", "list", identifier, "--roots-only", "--summary", "--compact"]
        )
        if not isinstance(roots, list):
            raise OperationalError(f"{identifier} comment response is not a list")
        comments: list[dict[str, Any]] = []
        for root in roots:
            root_id = root.get("id") if isinstance(root, dict) else None
            if not root_id:
                raise OperationalError(f"{identifier} comment root is missing id")
            thread = self._json(
                [
                    "issue",
                    "comment",
                    "list",
                    identifier,
                    "--thread",
                    str(root_id),
                    "--tail",
                    "30",
                    "--compact",
                ]
            )
            if not isinstance(thread, list):
                raise OperationalError(f"{identifier} thread {root_id} is not a list")
            comments.extend(item for item in thread if isinstance(item, dict))
        return comments

    def download_attachment(self, attachment: Mapping[str, Any], output_dir: Path) -> Path:
        attachment_id = attachment.get("id")
        filename = attachment.get("filename")
        if not attachment_id or not filename:
            raise OperationalError("attachment is missing id or filename")
        command = [
            "multica",
            "attachment",
            "download",
            str(attachment_id),
            "--output-dir",
            str(output_dir),
        ]
        try:
            result = self._runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise OperationalError(f"failed to download attachment {filename}: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown CLI error"
            raise OperationalError(f"failed to download attachment {filename}: {detail}")
        path = output_dir / str(filename)
        if not path.is_file():
            raise OperationalError(f"downloaded attachment not found: {filename}")
        return path

    def reset_iclr21(self) -> None:
        command = ["multica", "issue", "status", ICLR21, "backlog", "--no-start"]
        try:
            result = self._runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise OperationalError(f"failed to enforce ICLR-21 backlog: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown CLI error"
            raise OperationalError(f"failed to enforce ICLR-21 backlog: {detail}")


class FixtureClient:
    def __init__(self, fixture_path: Path):
        try:
            self.data = json.loads(fixture_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OperationalError(f"cannot load fixture {fixture_path}: {exc}") from exc
        self.enforced = False

    def _section(self, identifier: str) -> dict[str, Any]:
        key = "iclr20" if identifier == ICLR20 else "iclr21"
        value = self.data.get(key)
        if not isinstance(value, dict):
            raise OperationalError(f"fixture is missing object {key}")
        return value

    def get_issue(self, identifier: str) -> dict[str, Any]:
        issue = self._section(identifier).get("issue")
        if not isinstance(issue, dict):
            raise OperationalError(f"fixture {identifier} issue is invalid")
        return issue

    def get_comments(self, identifier: str) -> list[dict[str, Any]]:
        comments = self._section(identifier).get("comments", [])
        if not isinstance(comments, list):
            raise OperationalError(f"fixture {identifier} comments are invalid")
        return comments

    def fixture_attachments(self, identifier: str) -> tuple[dict[str, Any], dict[str, str]]:
        attachments = self._section(identifier).get("attachments", {})
        if not isinstance(attachments, dict):
            raise OperationalError(f"fixture {identifier} attachments are invalid")
        return attachments, {name: f"fixture:{name}" for name in attachments}

    def reset_iclr21(self) -> None:
        self._section(ICLR21)["issue"]["status"] = "backlog"
        self.enforced = True


def _all_attachments(issue: Mapping[str, Any], comments: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for owner in [issue, *comments]:
        for attachment in owner.get("attachments", []) or []:
            if not isinstance(attachment, dict):
                continue
            key = str(attachment.get("id") or attachment.get("filename") or id(attachment))
            if key not in seen:
                seen.add(key)
                items.append(attachment)
    return items


def _read_json_attachments(
    client: MulticaClient,
    issue: Mapping[str, Any],
    comments: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    documents: dict[str, Any] = {}
    sources: dict[str, str] = {}
    candidates = [
        attachment
        for attachment in _all_attachments(issue, comments)
        if str(attachment.get("filename", "")).lower().endswith(".json")
        and int(attachment.get("size_bytes") or 0) <= 2_000_000
    ]
    if not candidates:
        return documents, sources
    with tempfile.TemporaryDirectory(prefix=".iclr-gate-", dir=Path.cwd()) as directory:
        output_dir = Path(directory)
        for attachment in candidates:
            path = client.download_attachment(attachment, output_dir)
            try:
                documents[path.name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise OperationalError(f"cannot parse JSON attachment {path.name}: {exc}") from exc
            sources[path.name] = f"attachment:{attachment.get('id')}:{path.name}"
    return documents, sources


def read_evidence(client: Any, identifier: str) -> IssueEvidence:
    issue = client.get_issue(identifier)
    comments = client.get_comments(identifier)
    if isinstance(client, FixtureClient):
        attachments, sources = client.fixture_attachments(identifier)
    else:
        attachments, sources = _read_json_attachments(client, issue, comments)
    return IssueEvidence(issue, comments, attachments, sources)


def _path(document: Any, dotted: str) -> Any:
    current = document
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _first(documents: Iterable[Any], paths: Sequence[str]) -> tuple[Any, str | None]:
    for document in documents:
        source = document[0]
        value = document[1]
        for path in paths:
            found = _path(value, path)
            if found is not None:
                return found, f"{source}:{path}"
    return None, None


def _documents(evidence: IssueEvidence) -> list[tuple[str, Any]]:
    return [(evidence.attachment_sources.get(name, name), value) for name, value in evidence.attachments.items()]


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _check(
    check_id: str,
    passed: bool,
    actual: Any,
    expected: Any,
    evidence: Iterable[str | None],
    reason: str,
) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        status="PASS" if passed else "FAIL",
        actual=actual,
        expected=expected,
        evidence=[item for item in evidence if item],
        reason=None if passed else reason,
    )


def _smoke_declarations(evidence: IssueEvidence) -> list[tuple[bool | None, str]]:
    declarations: list[tuple[bool | None, str]] = []
    metadata = evidence.issue.get("metadata") or {}
    if isinstance(metadata, Mapping) and "smoke_pass" in metadata:
        declarations.append((_as_bool(metadata["smoke_pass"]), "ICLR-20.metadata.smoke_pass"))
    pattern = re.compile(r"\bsmoke_pass\s*[:=]\s*(`?)(true|false)\1", re.IGNORECASE)
    for comment in evidence.comments:
        for match in pattern.finditer(str(comment.get("content", ""))):
            declarations.append((_as_bool(match.group(2)), f"comment:{comment.get('id')}:smoke_pass"))
    for source, document in _documents(evidence):
        if isinstance(document, Mapping) and "smoke_pass" in document:
            declarations.append((_as_bool(document["smoke_pass"]), f"{source}:smoke_pass"))
    return declarations


def _has_filename(evidence: IssueEvidence, *patterns: str) -> tuple[bool, list[str]]:
    matches = sorted(
        filename
        for filename in evidence.filenames
        if any(re.search(pattern, filename, re.IGNORECASE) for pattern in patterns)
    )
    return bool(matches), [f"attachment:{name}" for name in matches]


def evaluate(iclr20: IssueEvidence, iclr21: IssueEvidence) -> tuple[list[CheckResult], bool]:
    checks: list[CheckResult] = []
    documents20 = _documents(iclr20)
    declarations = _smoke_declarations(iclr20)
    parsed = [value for value, _ in declarations if value is not None]
    distinct = set(parsed)
    smoke_true = len(declarations) >= 1 and len(parsed) == len(declarations) and distinct == {True}
    status20 = str(iclr20.issue.get("status", ""))
    status_smoke_ok = status20 == "done" and smoke_true
    checks.append(
        _check(
            "ICLR20.STATUS_SMOKE_PASS",
            status_smoke_ok,
            {"status": status20, "declarations": [value for value, _ in declarations]},
            {"status": "done", "smoke_pass": "unambiguous true"},
            [source for _, source in declarations] + ["ICLR-20.status"],
            "ICLR-20 is not done with a present, parseable, non-conflicting smoke_pass=true",
        )
    )

    baseline, baseline_source = _first(documents20, ["baseline"])
    scorer, scorer_source = _first(
        documents20,
        ["baseline.official_scorer_invoked", "baseline_failure.official_scorer_invoked"],
    )
    equivalent, equivalent_source = _first(
        documents20,
        ["baseline.is_equivalent_executed", "baseline_failure.is_equivalent_executed"],
    )
    parser, parser_source = _first(
        documents20,
        ["baseline.parser_success", "baseline.parser_pass", "baseline.parsed"],
    )
    solver, solver_source = _first(
        documents20,
        ["baseline.solver_success", "baseline.solver_completed", "baseline.response_extracted"],
    )
    baseline_ok = isinstance(baseline, Mapping) and all(
        _as_bool(value) is True for value in (scorer, equivalent, parser, solver)
    )
    checks.append(
        _check(
            "ICLR20.BASELINE_OFFICIAL_LOOP",
            baseline_ok,
            {"baseline": baseline, "solver": solver, "parser": parser, "scorer": scorer, "is_equivalent": equivalent},
            "solver + parser + official scorer is_equivalent closed loop",
            [baseline_source, solver_source, parser_source, scorer_source, equivalent_source],
            "baseline solver/parser/official is_equivalent loop is incomplete or unproven",
        )
    )

    metrics, metrics_source = _first(
        documents20,
        ["actual_counts.gepa_unique_evaluator_executions", "gepa.metric_calls", "gepa_metrics_count"],
    )
    proposals, proposals_source = _first(
        documents20,
        ["actual_counts.gepa_proposals", "gepa.proposals", "gepa_proposal_count"],
    )
    metrics_number = _number(metrics)
    proposals_number = _number(proposals)
    gepa_ok = metrics_number is not None and metrics_number >= 2 and proposals_number is not None and proposals_number >= 1
    checks.append(
        _check(
            "ICLR20.GEPA_2_METRIC_1_PROPOSAL",
            gepa_ok,
            {"metric_calls": metrics, "proposals": proposals},
            {"metric_calls": ">=2", "proposals": ">=1"},
            [metrics_source, proposals_source],
            "GEPA 2 metric + 1 proposal evidence is missing or incomplete",
        )
    )

    condition, condition_source = _first(documents20, ["condition", "run.condition", "config.condition"])
    components, components_source = _first(documents20, ["best_candidate.component_keys", "prompt_change.component_keys"])
    changed, changed_source = _first(documents20, ["best_candidate.changed_from_seed", "prompt_change.changed_from_seed"])
    allowed_components = {"prompt", "system_prompt", "current_system_prompt"}
    components_ok = isinstance(components, list) and bool(components) and set(components) <= allowed_components
    prompt_only_ok = condition == "prompt-only" and components_ok and _as_bool(changed) is True
    checks.append(
        _check(
            "ICLR20.PROMPT_ONLY_CHANGE",
            prompt_only_ok,
            {"condition": condition, "component_keys": components, "changed_from_seed": changed},
            "prompt-only with a changed prompt and no non-prompt component",
            [condition_source, components_source, changed_source],
            "prompt-only mutation is missing, unchanged, or includes non-prompt components",
        )
    )

    leakage, leakage_source = _first(documents20, ["leakage"])
    leakage_bools = []
    if isinstance(leakage, Mapping):
        leakage_bools = [value for key, value in leakage.items() if key != "status" and isinstance(value, bool)]
    leakage_ok = (
        isinstance(leakage, Mapping)
        and str(leakage.get("status", "")).upper() == "PASS"
        and bool(leakage_bools)
        and all(leakage_bools)
    )
    checks.append(
        _check(
            "ICLR20.LEAKAGE_PASS",
            leakage_ok,
            leakage,
            "PASS with all declared leakage safeguards true",
            [leakage_source],
            "leakage check is missing, not PASS, or contains a failed safeguard",
        )
    )

    secret_absent, secret_source = _first(documents20, ["leakage.secret_values_absent_from_artifacts"])
    sealed_excluded, sealed_source = _first(
        documents20, ["leakage.optimizer_context_excludes_reference_and_sealed_results"]
    )
    split_safe, split_source = _first(documents20, ["leakage.selected_sample_not_test_or_robustness"])
    repo_unchanged, repo_source = _first(documents20, ["leakage.frozen_repositories_unchanged"])
    repo_name, repo_name_source = _first(documents20, ["a_evolve_repo", "repositories.a_evolve_repo"])
    safety_ok = all(_as_bool(value) is True for value in (secret_absent, sealed_excluded, split_safe, repo_unchanged)) and (
        repo_name is None or "personal" in str(repo_name).lower() or "markymarkma" in str(repo_name).lower()
    )
    checks.append(
        _check(
            "ICLR20.SAFETY_BOUNDARIES",
            safety_ok,
            {
                "secret_values_absent": secret_absent,
                "sealed_feedback_excluded": sealed_excluded,
                "test_robustness_excluded": split_safe,
                "repositories_unchanged": repo_unchanged,
                "a_evolve_repo": repo_name,
            },
            "no credentials/sealed feedback exposure and no upstream mutation",
            [secret_source, sealed_source, split_source, repo_source, repo_name_source],
            "one or more safety boundaries are missing or failed",
        )
    )

    configured_success, configured_success_source = _first(
        documents20, ["limits.successful_api_calls", "max_successful_api_calls"]
    )
    actual_success, actual_success_source = _first(
        documents20, ["actual_counts.successful_api_calls", "successful_api_calls"]
    )
    configured_retries, configured_retries_source = _first(
        documents20, ["limits.network_retries", "max_network_retries"]
    )
    actual_retries, actual_retries_source = _first(
        documents20, ["actual_counts.network_retries", "network_retries"]
    )
    solver_timeout, solver_timeout_source = _first(
        documents20, ["limits.solver_timeout_seconds", "solver_timeout_seconds"]
    )
    proposal_timeout, proposal_timeout_source = _first(
        documents20, ["limits.proposal_timeout_seconds", "proposal_timeout_seconds"]
    )
    wall_limit, wall_limit_source = _first(documents20, ["limits.wall_time_seconds", "wall_time_seconds"])
    wall_actual, wall_actual_source = _first(documents20, ["actual_wall_time_seconds", "wall_time_seconds"])
    budget_values = {
        "configured_successful_calls": configured_success,
        "actual_successful_calls": actual_success,
        "configured_network_retries": configured_retries,
        "actual_network_retries": actual_retries,
        "solver_timeout_seconds": solver_timeout,
        "proposal_timeout_seconds": proposal_timeout,
        "wall_limit_seconds": wall_limit,
        "wall_actual_seconds": wall_actual,
    }
    numeric_budget = {key: _number(value) for key, value in budget_values.items()}
    budget_ok = all(value is not None for value in numeric_budget.values()) and (
        numeric_budget["configured_successful_calls"] <= SMOKE_SUCCESS_LIMIT
        and numeric_budget["actual_successful_calls"] <= SMOKE_SUCCESS_LIMIT
        and numeric_budget["configured_network_retries"] <= SMOKE_RETRY_LIMIT
        and numeric_budget["actual_network_retries"] <= SMOKE_RETRY_LIMIT
        and numeric_budget["solver_timeout_seconds"] <= SOLVER_TIMEOUT_LIMIT
        and numeric_budget["proposal_timeout_seconds"] <= PROPOSAL_TIMEOUT_LIMIT
        and numeric_budget["wall_limit_seconds"] <= WALL_TIME_LIMIT
        and numeric_budget["wall_actual_seconds"] <= WALL_TIME_LIMIT
    )
    checks.append(
        _check(
            "ICLR20.SMOKE_HARD_BUDGET",
            budget_ok,
            budget_values,
            {
                "successful_calls": "<=4 configured and actual",
                "network_retries": "<=2 configured and actual",
                "timeouts_seconds": "solver<=90, proposal<=180",
                "wall_seconds": "configured and actual <=720",
            },
            [
                configured_success_source,
                actual_success_source,
                configured_retries_source,
                actual_retries_source,
                solver_timeout_source,
                proposal_timeout_source,
                wall_limit_source,
                wall_actual_source,
            ],
            "smoke hard-budget fields are missing or exceed a hard limit",
        )
    )

    usage, usage_source = _first(documents20, ["usage_and_cost", "usage"])
    usage_ok = False
    if isinstance(usage, Mapping):
        totals = usage.get("provider_usage_totals") or usage.get("tokens")
        usage_present = _as_bool(usage.get("provider_usage_present"))
        pricing_verified = _as_bool(usage.get("pricing_source_verified"))
        cost = _number(usage.get("cost_usd"))
        usage_ok = isinstance(totals, Mapping) and usage_present is True and (
            (pricing_verified is True and cost is not None)
            or (pricing_verified is False and bool(usage.get("reason")) and usage.get("cost_upper_bound_usd") is not None)
        )
    checks.append(
        _check(
            "ICLR20.USAGE_COST_ACCOUNTING",
            usage_ok,
            usage,
            "provider usage plus verified cost, or explicit unverifiable pricing with a numeric upper bound",
            [usage_source],
            "usage/cost evidence is missing or cannot bound consumption",
        )
    )

    required_groups = {
        "machine_summary": (r"smoke.*summary.*\.json$",),
        "redacted_log": (r"redacted.*\.jsonl$",),
        "timeout_records": (r"timeout.*\.jsonl$",),
        "run_config": (r"config.*\.json$",),
        "prompt_diff": (r"prompt.*\.diff$",),
        "leakage_evidence": (r"leak.*\.(md|json)$",),
    }
    attachment_actual: dict[str, list[str]] = {}
    attachment_sources: list[str] = []
    attachment_ok = True
    for group, patterns in required_groups.items():
        matched, sources = _has_filename(iclr20, *patterns)
        attachment_actual[group] = [source.removeprefix("attachment:") for source in sources]
        attachment_sources.extend(sources)
        attachment_ok = attachment_ok and matched
    checks.append(
        _check(
            "ICLR20.REQUIRED_ARTIFACTS",
            attachment_ok,
            attachment_actual,
            {group: "at least one attachment" for group in required_groups},
            attachment_sources,
            "one or more required smoke evidence attachments are missing",
        )
    )

    status, status_source = _first(documents20, ["status"])
    stop_reason, stop_source = _first(documents20, ["stop_reason"])
    formal_allowed, formal_source = _first(documents20, ["formal_experiments_allowed"])
    anomalies_ok = str(status).lower() in {"passed", "pass", "completed", "success"} and not stop_reason and _as_bool(formal_allowed) is True
    checks.append(
        _check(
            "ICLR20.NO_UNEXPLAINED_ANOMALY",
            anomalies_ok,
            {"status": status, "stop_reason": stop_reason, "formal_experiments_allowed": formal_allowed},
            "successful completion, no stop reason, formal experiments allowed",
            [status_source, stop_source, formal_source],
            "smoke summary is stopped/failed, contains an unexplained stop reason, or does not allow formal experiments",
        )
    )

    smoke_gate_pass = all(check.status == "PASS" for check in checks)
    status21 = str(iclr21.issue.get("status", ""))
    state_ok = smoke_gate_pass or status21 == "backlog"
    checks.append(
        _check(
            "ICLR21.STATE_DEPENDENCY",
            state_ok,
            {"iclr20_gate_pass": smoke_gate_pass, "iclr21_status": status21},
            "ICLR-21 remains backlog until every ICLR-20 gate passes",
            ["ICLR-20 evaluated checks", "ICLR-21.status"],
            "ICLR-21 is not backlog although ICLR-20 is not fully approved",
        )
    )

    documents21 = _documents(iclr21)
    budget, budget_source = _first(documents21, ["formal_budget", "budget", "config"])
    if budget is None:
        for source, document in documents21:
            if isinstance(document, Mapping) and any(
                key in document for key in ("repetitions", "seeds", "requests_per_condition", "max_successful_api_calls")
            ):
                budget, budget_source = document, source
                break
    budget_paths = {
        "repetitions_or_seeds": ("repetitions", "repeat_count", "seeds", "seed"),
        "requests_per_condition": ("requests_per_condition",),
        "max_successful_calls": ("max_successful_api_calls", "max_successful_calls"),
        "max_network_retries": ("max_network_retries",),
        "solver_timeout_seconds": ("solver_timeout_seconds",),
        "proposal_timeout_seconds": ("proposal_timeout_seconds",),
        "wall_time_seconds": ("wall_time_seconds", "total_wall_time_seconds"),
        "input_token_limit": ("input_token_limit", "max_input_tokens"),
        "output_token_limit": ("output_token_limit", "max_output_tokens"),
        "index12_policy": ("index12_policy", "index_12_policy"),
        "config_hash": ("config_hash", "sha256", "hash"),
    }
    budget_actual: dict[str, Any] = {}
    if isinstance(budget, Mapping):
        for label, aliases in budget_paths.items():
            budget_actual[label] = next((budget.get(alias) for alias in aliases if budget.get(alias) is not None), None)
        budget_actual["cost_limit_or_explanation"] = budget.get("total_cost_limit_usd")
        if budget_actual["cost_limit_or_explanation"] is None:
            budget_actual["cost_limit_or_explanation"] = budget.get("cost_unverifiable_reason")
        budget_actual["frozen"] = budget.get("frozen")
    budget_complete = isinstance(budget, Mapping) and all(
        value is not None and value != "" for value in budget_actual.values()
    ) and _as_bool(budget_actual.get("frozen")) is True
    budget_required = status21 in STARTED_STATUSES
    budget_check_ok = budget_complete if budget_required or smoke_gate_pass else True
    checks.append(
        _check(
            "ICLR21.FROZEN_FORMAL_BUDGET",
            budget_check_ok,
            {"required_now": budget_required or smoke_gate_pass, "fields": budget_actual},
            "frozen formal budget with repetitions/seeds, requests, calls, retries, 90/180 timeouts, wall, token caps, cost handling, index 12 policy, and config hash",
            [budget_source],
            "ICLR-21 lacks a complete frozen formal budget required before start",
        )
    )
    allow_start = smoke_gate_pass and budget_complete
    return checks, allow_start


def build_report(
    client: Any,
    enforce: bool = False,
    now: Callable[[], datetime] | None = None,
) -> GateReport:
    read_at = (now or (lambda: datetime.now(UTC)))().isoformat().replace("+00:00", "Z")
    iclr20 = read_evidence(client, ICLR20)
    iclr21 = read_evidence(client, ICLR21)
    checks, allow_start = evaluate(iclr20, iclr21)
    actions: list[str] = []
    status21 = str(iclr21.issue.get("status", ""))
    if enforce and not allow_start and status21 in STARTED_STATUSES:
        client.reset_iclr21()
        actions.append("ICLR-21 reset to backlog with --no-start")
    failures = [check.reason for check in checks if check.status == "FAIL" and check.reason]
    return GateReport(
        overall="PASS" if not failures else "FAIL",
        allow_iclr21_start=allow_start,
        failure_reasons=failures,
        checks=checks,
        read_at=read_at,
        enforced_actions=actions,
    )


def _human(report: GateReport) -> str:
    lines = [
        f"Overall: {report.overall}",
        f"Allow ICLR-21 start: {'YES' if report.allow_iclr21_start else 'NO'}",
        f"Read at: {report.read_at}",
        "",
    ]
    for check in report.checks:
        lines.append(f"[{check.status}] {check.check_id}")
        lines.append(f"  actual: {json.dumps(check.actual, ensure_ascii=False, sort_keys=True)}")
        lines.append(f"  expected: {json.dumps(check.expected, ensure_ascii=False, sort_keys=True)}")
        lines.append(f"  evidence: {', '.join(check.evidence) or 'none'}")
        if check.reason:
            lines.append(f"  reason: {check.reason}")
    if report.enforced_actions:
        lines.extend(["", "Enforced actions:", *[f"- {action}" for action in report.enforced_actions]])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iclr-state-gate",
        description="Validate ICLR-20 smoke evidence and ICLR-21 launch state using the multica CLI.",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--enforce",
        action="store_true",
        help="only reset a prematurely started ICLR-21 to backlog --no-start; never starts work",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        help="read an offline fixture instead of multica (for tests and incident reproduction)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        client: Any = FixtureClient(args.fixture) if args.fixture else MulticaClient()
        report = build_report(client, enforce=args.enforce)
    except OperationalError as exc:
        error = {
            "overall": "ERROR",
            "allow_iclr21_start": False,
            "failure_reasons": [str(exc)],
            "checks": [],
            "read_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "enforced_actions": [],
        }
        if args.json:
            print(json.dumps(error, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"Operational error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(_human(report))
    return 0 if report.overall == "PASS" and report.allow_iclr21_start else 1


if __name__ == "__main__":
    raise SystemExit(main())
