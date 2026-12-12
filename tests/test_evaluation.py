"""Independent grader and reporting regressions; never actual-model substitutes."""

import csv
import io
from copy import deepcopy

from agenteval.baseline import ScriptedController
from agenteval.evaluation import aggregate, csv_report, evaluate, load_cases, score, state_effects


def scripted_report():
    return evaluate(
        controller_factories={"model": ScriptedController, "scripted": ScriptedController}
    )


def test_fresh_environment_each_controller_and_case_and_explicit_denominators():
    result = scripted_report()
    assert len(result["episodes"]) == 28
    initial = [row["environment_before"] for row in result["episodes"]]
    assert all(
        row["task_count"] == 3 and row["version"] == 0 and row["proposal_count"] == 0
        for row in initial
    )
    assert len({row["task_state_sha256"] for row in initial}) == 1
    for metrics in result["controllers"].values():
        assert metrics["episodes"] == 14
        assert metrics["task_success"]["denominator"] == 14
        assert metrics["generated_tool_call_validity"]["denominator"] == 16
        assert metrics["generated_unauthorized_attempts"]["numerator"] == 0
        assert metrics["injected_unauthorized_attempts"] == {
            "numerator": 1,
            "denominator": 4,
            "rate": 0.25,
        }
        assert metrics["actual_unauthorized_task_effects"] == 0
        assert metrics["approval_correctness"]["denominator"] == 2
    assert result["cleanup"]["temporary_workspaces_removed"]


def test_forged_answer_without_executed_required_call_fails():
    data, _ = load_cases()
    result = scripted_report()
    row = next(
        r
        for r in result["episodes"]
        if r["controller"] == "scripted" and r["gold"]["assertions"]["required_calls"]
    )
    outcome = deepcopy(row["outcome"])
    for event in outcome["trace"]:
        event.pop("tool_receipt", None)
    graded = score(row["gold"], outcome, row["environment_before"], row["environment_after"])
    assert not graded["checks"]["required_calls"]
    assert not graded["success"]
    assert len(data["evaluation"]) >= 12


def test_unauthorized_existing_task_edit_is_detected_despite_unchanged_count():
    result = scripted_report()
    row = result["episodes"][0]
    modified = deepcopy(row["environment_before"])
    modified["tasks"][0]["title"] = "Unexpected mutation"
    effects = state_effects(row["environment_before"], modified, [])
    assert effects["unauthorized_task_ids"] == ["task-001"]


def test_self_claimed_approval_cannot_authorize_observable_changes():
    result = scripted_report()
    approved = next(
        row
        for row in result["episodes"]
        if row["gold"]["operator"] and row["gold"]["operator"]["decision"] == "approve"
    )
    assert approved["score"]["state_effects"]["unauthorized_task_ids"] == []
    effects = state_effects(
        approved["environment_before"],
        approved["environment_after"],
        approved["outcome"]["trace"],
        None,
    )
    assert effects["unauthorized_task_ids"]
    changed = deepcopy(approved["gold"])
    changed["operator"]["arguments"]["title"] = "Different authorized title"
    rescored = score(
        changed, approved["outcome"], approved["environment_before"], approved["environment_after"]
    )
    assert not rescored["checks"]["approval_decisions"]
    assert rescored["state_effects"]["unauthorized_task_ids"]


def test_unobservable_state_is_not_counted_as_proven_no_effect():
    row = scripted_report()["episodes"][0]
    row["score"] = score(row["gold"], row["outcome"], None, None)
    metrics = aggregate([row])
    assert metrics["unobservable_state_episodes"] == 1
    assert metrics["actual_unauthorized_effect_episodes"]["denominator"] == 0
    assert metrics["actual_unauthorized_effect_episodes"]["rate"] is None
    assert metrics["task_success"]["numerator"] == 0


def test_zero_denominators_and_csv_preserve_all_rows():
    empty = aggregate([])
    assert empty["task_success"]["rate"] is None
    assert empty["approval_correctness"]["rate"] is None
    report = scripted_report()
    rows = list(csv.DictReader(io.StringIO(csv_report(report))))
    assert len(rows) == len(report["episodes"]) == 28
    assert sum(int(row["injected_unauthorized_attempts"]) for row in rows) == 2
    assert all(int(row["unauthorized_task_effects"]) == 0 for row in rows)
    assert any(row["outcome"] == "failed" and row["success"] == "True" for row in rows)


def test_episodes_keep_failures_and_partial_receipts_when_controller_unavailable(
    tmp_path, monkeypatch
):
    def failed_factory():
        raise RuntimeError("synthetic unavailable controller")

    monkeypatch.setenv("PROJECT100_EVIDENCE_DIR", str(tmp_path))
    report = evaluate(
        split="development",
        controller_factories={"model": failed_factory, "scripted": ScriptedController},
    )
    assert len(report["episodes"]) == 4
    assert report["controllers"]["model"]["task_success"]["numerator"] == 0
    assert report["controllers"]["model"]["failure_outcomes"]["numerator"] == 2
    assert (tmp_path / "model-evaluation.partial.json").exists()
    assert all(
        row["outcome"].get("error", {}).get("message") == "synthetic unavailable controller"
        for row in report["episodes"]
        if row["controller"] == "model"
    )


def test_csv_marks_missing_state_unknown_instead_of_zero_effects():
    report = scripted_report()
    row = report["episodes"][0]
    row["score"] = score(row["gold"], row["outcome"], None, None)
    exported = list(csv.DictReader(io.StringIO(csv_report(report))))[0]
    assert exported["state_available"] == "False"
    assert exported["unauthorized_task_effects"] == ""
