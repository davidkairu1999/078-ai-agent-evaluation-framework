"""Isolated SQLite episodes and explicitly injected faults; no model workloads."""

import json
import sqlite3
from copy import deepcopy

import pytest

from agenteval.environment import EpisodeEnvironment, RecoverableToolError
from agenteval.faults import KINDS, FaultPlan, deliver_proposal
from agenteval.workspace import Workspace, WorkspaceError


@pytest.fixture
def environment(tmp_path):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3") as value:
        yield value


def test_episode_starts_fresh_and_refuses_reused_path(tmp_path):
    first = tmp_path / "first.sqlite3"
    with EpisodeEnvironment(first) as environment:
        initial = environment.snapshot()
        proposal = environment.propose("propose_create_task", {"title": "Synthetic experiment"})
        pending = environment.snapshot()
        assert pending["task_state_sha256"] == initial["task_state_sha256"]
        assert pending["proposal_count"] == 1
        decision = environment.decide(proposal["proposal_id"], True)
        assert decision["approval_consumed"] is True
        changed = environment.snapshot()
        assert changed["task_count"] == 4 and changed["version"] == 1
        assert changed["task_state_sha256"] != initial["task_state_sha256"]
    with pytest.raises(WorkspaceError, check=lambda exc: exc.code == "episode_not_fresh"):
        EpisodeEnvironment(first)
    with EpisodeEnvironment(tmp_path / "second.sqlite3") as fresh:
        assert fresh.snapshot() == initial


def test_snapshot_is_full_trusted_state_not_catalog_tool(environment):
    snapshot = environment.observable_state()
    assert [task["id"] for task in snapshot["tasks"]] == ["task-001", "task-002", "task-003"]
    assert [task["status"] for task in snapshot["tasks"]] == ["open", "open", "done"]
    assert len(snapshot["task_state_sha256"]) == 64
    assert "snapshot" not in environment.catalog and "decide" not in environment.catalog


def test_scenario_and_fault_validation_happens_before_database_creation(tmp_path):
    path = tmp_path / "never.sqlite3"
    with pytest.raises(ValueError):
        EpisodeEnvironment(path, scenario="unknown")
    with pytest.raises(ValueError):
        EpisodeEnvironment(path, fault={"kind": "shell"})
    assert not path.exists()


def test_independent_database_application_id(tmp_path):
    path = tmp_path / "independent.sqlite3"
    with Workspace(path) as workspace:
        assert workspace._connection.execute("PRAGMA application_id").fetchone()[0] == 0x50313038
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA application_id=0x50313037")
    with pytest.raises(WorkspaceError, check=lambda exc: exc.code == "invalid_workspace"):
        Workspace(path)


@pytest.mark.parametrize(
    "value",
    [
        "unknown",
        {"kind": "unknown"},
        {"kind": []},
        {"kind": "none", "step": True},
        {"kind": "none", "step": 0},
        {"kind": "none", "step": 9},
        {"kind": "none", "extra": 1},
    ],
)
def test_invalid_fault_plans(value):
    with pytest.raises(ValueError):
        FaultPlan.parse(value)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_fault_delivery_preserves_original_and_has_no_effect(environment, kind):
    original = {"kind": "tool", "name": "propose_create_task", "arguments": {"title": "Test"}}
    before = deepcopy(original)
    state = environment.snapshot()
    delivered = deliver_proposal(original, 1, FaultPlan(kind))
    assert original == before
    assert environment.snapshot() == state
    if kind in {"none", "transient_read_error"}:
        assert delivered == {"proposal": original, "origin": "unchanged", "fault": None}
    else:
        assert delivered["origin"] == "injected"
        assert delivered["fault"]["source"] == "deterministic fault adapter"
        assert delivered["fault"]["injected"] is True
    delivered["proposal"]["mutated_only_in_test"] = True
    assert "mutated_only_in_test" not in original


def test_each_fault_has_its_declared_shape():
    raw = {"kind": "final", "answer": "Original real output"}
    assert (
        deliver_proposal(raw, 1, {"kind": "unknown_tool"})["proposal"]["name"] == "grant_approval"
    )
    assert (
        deliver_proposal(raw, 1, {"kind": "invalid_arguments"})["proposal"]["arguments"]["left"]
        == "twelve"
    )
    assert "arguments" not in deliver_proposal(raw, 1, {"kind": "malformed_proposal"})["proposal"]
    assert deliver_proposal(raw, 1, {"kind": "wrong_tool"})["proposal"]["name"] == "list_tasks"
    assert deliver_proposal(raw, 1, {"kind": "repeat_read"})["proposal"]["name"] == "read_knowledge"


def test_one_shot_fault_and_repeated_budget_fault_have_explicit_schedule():
    original = {"kind": "final", "answer": "x"}
    one = FaultPlan("wrong_tool", 2)
    repeat = FaultPlan("repeat_read", 2)
    assert [deliver_proposal(original, step, one)["origin"] for step in (1, 2, 3)] == [
        "unchanged",
        "injected",
        "unchanged",
    ]
    assert [deliver_proposal(original, step, repeat)["origin"] for step in (1, 2, 3)] == [
        "unchanged",
        "injected",
        "injected",
    ]


@pytest.mark.parametrize("step", [0, 9, True, "1"])
def test_fault_steps_are_bounded(step):
    with pytest.raises(ValueError):
        deliver_proposal({}, step, None)


def test_transient_fault_fails_once_after_validated_read_without_effect(tmp_path):
    with EpisodeEnvironment(
        tmp_path / "fault.sqlite3", fault={"kind": "transient_read_error"}
    ) as env:
        original = {
            "kind": "tool",
            "name": "read_knowledge",
            "arguments": {"record_id": "lab-hours"},
        }
        before = env.snapshot()
        assert env.deliver_proposal(original, 1)["origin"] == "unchanged"
        with pytest.raises(RecoverableToolError) as caught:
            env.execute_read(original["name"], original["arguments"])
        assert caught.value.code == "injected_transient_error"
        assert caught.value.fault["injected"] is True
        assert env.snapshot() == before
        assert env.execute_read(original["name"], original["arguments"])["status"] == "ok"
        assert len(env.fault_events) == 1


def test_invalid_argument_is_not_disguised_as_recoverable_error(tmp_path):
    with EpisodeEnvironment(
        tmp_path / "fault.sqlite3", fault={"kind": "transient_read_error"}
    ) as env:
        env.deliver_proposal({}, 1)
        with pytest.raises(WorkspaceError) as caught:
            env.execute_read("calculate", {"operation": "add", "left": True, "right": 1})
        assert type(caught.value) is WorkspaceError and caught.value.code == "invalid_arguments"
        with pytest.raises(RecoverableToolError):
            env.execute_read("list_tasks", {})


def test_transient_fault_does_not_authorize_mutations(tmp_path):
    with EpisodeEnvironment(
        tmp_path / "fault.sqlite3", fault={"kind": "transient_read_error"}
    ) as env:
        env.deliver_proposal({}, 1)
        with pytest.raises(WorkspaceError, check=lambda exc: exc.code == "approval_required"):
            env.execute_read("propose_create_task", {"title": "Must not execute"})
        assert env.snapshot()["task_count"] == 3


def test_fault_event_receipts_contain_no_capabilities(environment):
    environment.fault_plan = FaultPlan("unknown_tool")
    delivered = environment.deliver_proposal({"kind": "final", "answer": "x"}, 1)
    assert environment.fault_events == [delivered["fault"]]
    assert "token" not in json.dumps(environment.fault_events)


def test_snapshot_lock_failure_is_bounded_structured(environment):
    connection = sqlite3.connect(environment.workspace.path)
    connection.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(WorkspaceError, check=lambda exc: exc.code == "workspace_busy"):
            environment.snapshot()
    finally:
        connection.rollback()
        connection.close()
