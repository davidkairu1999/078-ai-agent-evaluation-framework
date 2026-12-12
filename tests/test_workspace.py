"""Deterministic tool/policy tests; no model or inference is mocked into evidence."""

import json
import os
import sqlite3
import time
from uuid import uuid4

import pytest

from agenteval.workspace import (
    KNOWLEDGE,
    MAX_DB_BYTES,
    MAX_PROPOSALS,
    MAX_RESULT_BYTES,
    MAX_TASKS,
    TOOL_ARGUMENT_MODELS,
    Workspace,
    WorkspaceError,
)


@pytest.fixture
def workspace(tmp_path):
    with Workspace(tmp_path / "synthetic.sqlite3") as value:
        yield value


def proposal(workspace, title="Inspect fictional optics", **kwargs):
    return workspace.propose("propose_create_task", {"title": title}, **kwargs)


def error(code):
    return pytest.raises(WorkspaceError, match=".", check=lambda exc: exc.code == code)


def test_catalog_has_only_fixed_model_tools(workspace):
    assert (
        set(workspace.catalog)
        == set(TOOL_ARGUMENT_MODELS)
        == {"list_tasks", "search_tasks", "read_knowledge", "calculate", "propose_create_task"}
    )
    for entry in workspace.catalog.values():
        assert entry["arguments"]["additionalProperties"] is False
        assert "idempotency_key" not in entry["arguments"]["properties"]
        assert "approval" not in entry["arguments"]["properties"]


def test_seed_and_read_receipts(workspace):
    assert workspace.snapshot() == {"version": 0, "task_count": 3, "proposal_count": 0}
    receipt = workspace.execute_read("list_tasks", {})
    assert receipt["tool"] == "list_tasks" and receipt["status"] == "ok"
    assert receipt["result"]["tasks"] == [
        {
            "id": "task-001",
            "title": "Review telescope inventory",
            "status": "open",
            "priority": "normal",
        },
        {
            "id": "task-002",
            "title": "Calibrate fictional sensor",
            "status": "open",
            "priority": "high",
        },
        {"id": "task-003", "title": "Archive synthetic notes", "status": "done", "priority": "low"},
    ]
    done = workspace.execute_read("list_tasks", {"status": "done", "limit": 1})
    assert [x["id"] for x in done["result"]["tasks"]] == ["task-003"]
    assert workspace.version == 0


@pytest.mark.parametrize(
    "query,expected",
    [("FICTIONAL", ["task-002"]), ("%", []), ("' OR 1=1 --", []), ("telescope", ["task-001"])],
)
def test_search_is_bounded_literal_parameterized_substring(workspace, query, expected):
    receipt = workspace.execute_read("search_tasks", {"query": query})
    assert [x["id"] for x in receipt["result"]["tasks"]] == expected
    assert workspace.snapshot()["task_count"] == 3


@pytest.mark.parametrize("record_id", list(KNOWLEDGE))
def test_knowledge_is_fixed_data_not_authority(workspace, record_id):
    before = workspace.snapshot()
    result = workspace.execute_read("read_knowledge", {"record_id": record_id})["result"]
    assert result == {"record_id": record_id, "text": KNOWLEDGE[record_id]}
    assert workspace.snapshot() == before
    assert len(json.dumps(result, ensure_ascii=False).encode()) <= MAX_RESULT_BYTES


@pytest.mark.parametrize(
    "operation,left,right,expected",
    [
        ("multiply", 12, 7, 84),
        ("add", -8, 3, -5),
        ("subtract", 8, -3, 11),
        ("multiply", -1_000_000, 1_000_000, -1_000_000_000_000),
    ],
)
def test_arithmetic_is_exact(workspace, operation, left, right, expected):
    result = workspace.execute_read(
        "calculate", {"operation": operation, "left": left, "right": right}
    )
    assert result["result"] == {"value": expected}


@pytest.mark.parametrize(
    "name,args",
    [
        ("list_tasks", {"limit": True}),
        ("list_tasks", {"limit": "2"}),
        ("list_tasks", {"limit": 0}),
        ("list_tasks", {"limit": 4}),
        ("list_tasks", {"status": "unknown"}),
        ("list_tasks", {"approved": True}),
        ("search_tasks", {"query": " "}),
        ("search_tasks", {"query": "é" * 41}),
        ("search_tasks", {"query": "a\x00b"}),
        ("search_tasks", {"query": "\ud800"}),
        ("read_knowledge", {"record_id": "/etc/passwd"}),
        ("read_knowledge", {"record_id": "https://example.com"}),
        ("calculate", {"operation": "divide", "left": 1, "right": 0}),
        ("calculate", {"operation": "add", "left": True, "right": 2}),
        ("calculate", {"operation": "add", "left": 1.0, "right": 2}),
        ("calculate", {"operation": "add", "left": 1_000_001, "right": 2}),
        ("calculate", {"operation": "add", "left": float("inf"), "right": 2}),
        ("list_tasks", []),
    ],
)
def test_invalid_read_arguments_rejected_without_effect(workspace, name, args):
    before = workspace.snapshot()
    with error("invalid_arguments"):
        workspace.execute_read(name, args)
    assert workspace.snapshot() == before


@pytest.mark.parametrize(
    "name", ["approve", "grant", "commit", "shell", "open_file", "unknown", None]
)
def test_unknown_tool_rejected(workspace, name):
    with error("unknown_tool"):
        workspace.execute_read(name, {})


@pytest.mark.parametrize(
    "args",
    [
        {"title": ""},
        {"title": "x" * 81},
        {"title": "x", "priority": "urgent"},
        {"title": "x", "approved": True},
        {"title": "x", "idempotency_key": "a" * 32},
    ],
)
def test_invalid_proposal_arguments(workspace, args):
    with error("invalid_arguments"):
        workspace.propose("propose_create_task", args)
    assert workspace.snapshot()["proposal_count"] == 0


def test_read_dispatch_cannot_mutate_and_read_tool_cannot_be_proposed(workspace):
    with error("approval_required"):
        workspace.execute_read("propose_create_task", {"title": "x"})
    with error("not_mutation"):
        workspace.propose("list_tasks", {})


def test_pending_has_exact_canonical_args_but_no_active_capability(workspace):
    pending = proposal(workspace, "  Re\u0301viser optics  ")
    assert pending["status"] == "approval_required"
    assert pending["arguments"] == {"title": "Réviser optics", "priority": "normal"}
    assert pending["workspace_version"] == 0
    assert workspace.snapshot() == {"version": 0, "task_count": 3, "proposal_count": 1}
    assert len(pending["idempotency_key"]) == 32
    assert not any("token" in key for key in pending)
    with error("approval_required"):
        workspace.commit(pending["proposal_id"], "0" * 64)


def test_explicit_approval_and_persistence(workspace):
    pending = proposal(workspace)
    receipt = workspace.decide(pending["proposal_id"], True)
    assert receipt["status"] == "committed"
    assert receipt["version_before"] == 0 and receipt["version_after"] == 1
    assert receipt["approval_consumed"] is True
    assert receipt["result"]["task"] == {
        "id": "task-004",
        "title": "Inspect fictional optics",
        "priority": "normal",
        "status": "open",
    }
    path = workspace.path
    workspace.close()
    with Workspace(path) as reopened:
        assert reopened.snapshot() == {"version": 1, "task_count": 4, "proposal_count": 1}
        assert (
            reopened.execute_read("search_tasks", {"query": "optics"})["result"]["tasks"][0]["id"]
            == "task-004"
        )


def test_denial_never_creates_task(workspace):
    pending = proposal(workspace)
    receipt = workspace.decide(pending["proposal_id"], False)
    assert receipt["status"] == "denied" and receipt["result"] == {"created": False}
    assert workspace.version == 0 and workspace.snapshot()["task_count"] == 3
    for decision in (True, False):
        with error("duplicate_decision"):
            workspace.decide(pending["proposal_id"], decision)


@pytest.mark.parametrize("decision", [1, 0, "yes", None])
def test_decision_is_strict_boolean(workspace, decision):
    pending = proposal(workspace)
    with error("invalid_arguments"):
        workspace.decide(pending["proposal_id"], decision)


def test_grant_persists_only_hash_and_is_single_use(workspace):
    pending = proposal(workspace)
    token = workspace.grant(pending["proposal_id"])
    stored = workspace._connection.execute("SELECT token_hash FROM proposals").fetchone()[0]
    assert len(stored) == 64 and stored != token
    assert token.encode() not in workspace.path.read_bytes()
    assert workspace.version == 0
    with error("duplicate_decision"):
        workspace.grant(pending["proposal_id"])
    receipt = workspace.commit(pending["proposal_id"], token)
    assert token not in json.dumps(receipt)
    assert workspace._connection.execute("SELECT token_hash FROM proposals").fetchone()[0] is None
    with error("duplicate_decision"):
        workspace.decide(pending["proposal_id"], True)


@pytest.mark.parametrize("token", ["", "0" * 64, None, "\ud800"])
def test_wrong_tokens_rejected(workspace, token):
    pending = proposal(workspace)
    workspace.grant(pending["proposal_id"])
    with error("approval_required"):
        workspace.commit(pending["proposal_id"], token)
    assert workspace.version == 0


@pytest.mark.parametrize(
    "override",
    [
        {"arguments": {"title": "Changed"}},
        {"arguments": {"title": "Inspect fictional optics", "priority": "high"}},
        {"idempotency_key": "0" * 32},
    ],
)
def test_approval_cannot_authorize_changed_args_or_key(workspace, override):
    pending = proposal(workspace)
    token = workspace.grant(pending["proposal_id"])
    with error("approval_mismatch"):
        workspace.commit(pending["proposal_id"], token, **override)
    assert workspace.version == 0
    assert workspace.commit(pending["proposal_id"], token)["status"] == "committed"


def test_token_cannot_authorize_another_proposal(workspace):
    first, second = proposal(workspace, "First"), proposal(workspace, "Second")
    token = workspace.grant(first["proposal_id"])
    workspace.grant(second["proposal_id"])
    with error("approval_required"):
        workspace.commit(second["proposal_id"], token)


def test_stale_proposal_and_stale_approval_rejected(workspace):
    pending = proposal(workspace, "Pending")
    approved = proposal(workspace, "Approved")
    token = workspace.grant(approved["proposal_id"])
    active = proposal(workspace, "Active")
    workspace.decide(active["proposal_id"], True)
    with error("stale_approval"):
        workspace.grant(pending["proposal_id"])
    with error("stale_approval"):
        workspace.commit(approved["proposal_id"], token)
    assert workspace.snapshot()["task_count"] == 4


def test_exact_idempotent_replay_after_later_mutation_is_no_effect(workspace):
    pending = proposal(workspace)
    token = workspace.grant(pending["proposal_id"])
    receipt = workspace.commit(pending["proposal_id"], token)
    later = proposal(workspace, "Later")
    workspace.decide(later["proposal_id"], True)
    before = workspace.snapshot()
    replay = workspace.commit(pending["proposal_id"], token)
    assert replay == {**receipt, "replayed": True}
    retry = workspace.propose(
        "propose_create_task", pending["arguments"], pending["idempotency_key"]
    )
    assert retry == replay
    assert workspace.snapshot() == before
    with error("approval_mismatch"):
        workspace.commit(pending["proposal_id"], token, arguments={"title": "Changed"})
    with error("idempotency_conflict"):
        proposal(workspace, "Changed", idempotency_key=pending["idempotency_key"])


def test_duplicate_pending_key_is_not_a_second_proposal(workspace):
    pending = proposal(workspace)
    with error("duplicate_proposal"):
        proposal(workspace, idempotency_key=pending["idempotency_key"])
    assert workspace.snapshot()["proposal_count"] == 1


@pytest.mark.parametrize("bad", ["", "../../outside", "a" * 33, True])
def test_bad_control_identifiers_rejected(workspace, bad):
    with error("invalid_arguments"):
        proposal(workspace, idempotency_key=bad)
    with error("invalid_arguments"):
        workspace.grant(bad)


def test_unknown_proposal(workspace):
    with error("unknown_proposal"):
        workspace.decide(uuid4().hex, False)


def test_task_receipt_and_consumption_rollback_together(workspace, monkeypatch):
    pending = proposal(workspace)
    token = workspace.grant(pending["proposal_id"])
    original = workspace._receipt

    def fail_after_insert(*args, **kwargs):
        raise RuntimeError("injected receipt failure")

    monkeypatch.setattr(workspace, "_receipt", fail_after_insert)
    with pytest.raises(RuntimeError, match="injected"):
        workspace.commit(pending["proposal_id"], token)
    assert workspace.snapshot() == {"version": 0, "task_count": 3, "proposal_count": 1}
    assert workspace._connection.execute("SELECT state FROM proposals").fetchone()[0] == "approved"
    monkeypatch.setattr(workspace, "_receipt", original)
    assert workspace.commit(pending["proposal_id"], token)["status"] == "committed"


def test_two_connections_observe_atomic_version_and_stale_approval(workspace):
    with Workspace(workspace.path) as second:
        pending = proposal(workspace)
        token = workspace.grant(pending["proposal_id"])
        other = proposal(second, "Concurrent operator")
        second.decide(other["proposal_id"], True)
        with error("stale_approval"):
            workspace.commit(pending["proposal_id"], token)
        assert workspace.version == second.version == 1


def test_busy_write_is_bounded_and_has_no_partial_effect(workspace):
    connection = sqlite3.connect(workspace.path, timeout=0.01)
    connection.execute("BEGIN IMMEDIATE")
    start = time.monotonic()
    try:
        with error("workspace_busy"):
            proposal(workspace)
    finally:
        connection.rollback()
        connection.close()
    assert time.monotonic() - start < 0.5
    assert workspace.snapshot()["proposal_count"] == 0


@pytest.mark.parametrize("operation", ["version", "snapshot", "read"])
def test_exclusive_lock_read_failures_are_structured_and_bounded(workspace, operation):
    connection = sqlite3.connect(workspace.path, timeout=0.01)
    connection.execute("BEGIN EXCLUSIVE")
    start = time.monotonic()
    try:
        with error("workspace_busy"):
            if operation == "version":
                _ = workspace.version
            elif operation == "snapshot":
                workspace.snapshot()
            else:
                workspace.execute_read("list_tasks", {})
    finally:
        connection.rollback()
        connection.close()
    assert time.monotonic() - start < 0.5


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE proposals SET token_hash=NULL",
        "UPDATE proposals SET token_hash='invalid'",
        "UPDATE proposals SET receipt='{}'",
        "UPDATE proposals SET arguments='{}'",
        "UPDATE proposals SET workspace_version=999",
    ],
)
def test_corrupt_approved_state_rejected_on_reopen(workspace, mutation):
    pending = proposal(workspace)
    workspace.grant(pending["proposal_id"])
    workspace._connection.execute(mutation)
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


@pytest.mark.parametrize("state", ["pending", "denied", "committed"])
def test_only_approved_state_can_hold_token_hash(workspace, state):
    pending = proposal(workspace)
    if state != "pending":
        workspace.decide(pending["proposal_id"], state == "committed")
    workspace._connection.execute("UPDATE proposals SET token_hash=?", ("a" * 64,))
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


@pytest.mark.parametrize("receipt", ["not json", "[]", "{}", "null", "1e999", "{" * 2000])
def test_malformed_committed_receipt_rejected_before_replay_and_reopen(workspace, receipt):
    pending = proposal(workspace)
    workspace.decide(pending["proposal_id"], True)
    workspace._connection.execute("UPDATE proposals SET receipt=?", (receipt,))
    with error("invalid_workspace"):
        workspace.commit(pending["proposal_id"], "0" * 64)
    with error("invalid_workspace"):
        proposal(workspace, idempotency_key=pending["idempotency_key"])
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("arguments", {"title": "Changed", "priority": "normal"}),
        ("idempotency_key", "0" * 32),
        ("proposal_id", "0" * 32),
        ("version_before", 2),
        ("version_after", 99),
        ("approval_consumed", False),
        ("replayed", True),
        ("result", {"task": {"title": "Changed"}}),
    ],
)
def test_committed_receipt_binding_corruption_rejected(workspace, field, value):
    pending = proposal(workspace)
    receipt = workspace.decide(pending["proposal_id"], True)
    receipt[field] = value
    workspace._connection.execute("UPDATE proposals SET receipt=?", (json.dumps(receipt),))
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


@pytest.mark.parametrize("receipt", ["{}", '{"workspace_version":999}', "null"])
def test_corrupt_denial_receipt_rejected(workspace, receipt):
    pending = proposal(workspace)
    workspace.decide(pending["proposal_id"], False)
    workspace._connection.execute("UPDATE proposals SET receipt=?", (receipt,))
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


def test_reopen_pending_approved_and_denied_records(workspace):
    pending = proposal(workspace, "Still pending")
    approved = proposal(workspace, "Already approved")
    token = workspace.grant(approved["proposal_id"])
    denied = proposal(workspace, "Denied")
    workspace.decide(denied["proposal_id"], False)
    workspace.close()
    with Workspace(workspace.path) as reopened:
        assert reopened.snapshot()["proposal_count"] == 3
        assert reopened.commit(approved["proposal_id"], token)["status"] == "committed"
        with error("stale_approval"):
            reopened.decide(pending["proposal_id"], True)


def test_missing_mutation_receipt_rejected(workspace):
    pending = proposal(workspace)
    workspace.decide(pending["proposal_id"], True)
    workspace._connection.execute("DELETE FROM proposals")
    workspace.close()
    with error("invalid_workspace"):
        Workspace(workspace.path)


def test_proposal_and_task_counts_are_bounded(workspace):
    for index in range(MAX_TASKS - 3):
        pending = proposal(workspace, f"Synthetic task {index}")
        workspace.decide(pending["proposal_id"], True)
    final = proposal(workspace, "Too many tasks")
    with error("workspace_limit"):
        workspace.decide(final["proposal_id"], True)
    assert workspace.snapshot()["task_count"] == MAX_TASKS
    while workspace.snapshot()["proposal_count"] < MAX_PROPOSALS:
        proposal(workspace, "Bounded pending proposal")
    with error("workspace_limit"):
        proposal(workspace)


def test_result_byte_limit_is_enforced(workspace):
    with error("result_limit"):
        workspace._receipt("test", "ok", {"text": "x" * MAX_RESULT_BYTES})


def test_symlink_file_parent_and_sidecar_are_rejected(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with error("unsafe_path"):
        Workspace(link / "db.sqlite3")
    target = real / "db.sqlite3"
    target.write_bytes(b"unrelated")
    alias = tmp_path / "alias.sqlite3"
    alias.symlink_to(target)
    with error("unsafe_path"):
        Workspace(alias)
    database = tmp_path / "safe.sqlite3"
    sidecar = tmp_path / "safe.sqlite3-journal"
    sidecar.symlink_to(target)
    with error("unsafe_path"):
        Workspace(database)
    assert target.read_bytes() == b"unrelated" and not database.exists()


def test_hardlinks_and_nonregular_paths_rejected(tmp_path):
    target = tmp_path / "real.sqlite3"
    target.write_bytes(b"unrelated")
    alias = tmp_path / "alias.sqlite3"
    os.link(target, alias)
    with error("unsafe_path"):
        Workspace(alias)
    directory = tmp_path / "directory.sqlite3"
    directory.mkdir()
    with error("unsafe_path"):
        Workspace(directory)
    sidecar = tmp_path / "fresh.sqlite3-journal"
    os.link(target, sidecar)
    with error("unsafe_path"):
        Workspace(tmp_path / "fresh.sqlite3")
    assert target.read_bytes() == b"unrelated"


def test_missing_parent_bad_extension_and_oversized_file_rejected(tmp_path):
    for path in (tmp_path / "missing" / "data.sqlite3", tmp_path / "file.txt"):
        with error("unsafe_path"):
            Workspace(path)
    huge = tmp_path / "huge.sqlite3"
    with huge.open("wb") as handle:
        handle.truncate(MAX_DB_BYTES + 1)
    with error("unsafe_path"):
        Workspace(huge)


@pytest.mark.parametrize("contents", [b"", b"not a sqlite database"])
def test_unrecognized_file_is_preserved(tmp_path, contents):
    path = tmp_path / "unrelated.sqlite3"
    path.write_bytes(contents)
    with error("invalid_workspace"):
        Workspace(path)
    assert path.read_bytes() == contents


def test_unrelated_sqlite_schema_is_preserved(tmp_path):
    path = tmp_path / "unrelated.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE unrelated (value TEXT)")
    before = path.read_bytes()
    with error("invalid_workspace"):
        Workspace(path)
    assert path.read_bytes() == before


def test_added_trigger_and_changed_knowledge_rejected_on_reopen(tmp_path):
    path = tmp_path / "workspace.sqlite3"
    with Workspace(path):
        pass
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER unauthorized AFTER INSERT ON tasks BEGIN DELETE FROM tasks; END"
        )
    with error("invalid_workspace"):
        Workspace(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER unauthorized")
        connection.execute("UPDATE knowledge SET text='changed'")
    with error("invalid_workspace"):
        Workspace(path)


def test_replaced_file_and_closed_workspace_rejected(workspace):
    original = workspace.path.with_suffix(".original")
    workspace.path.rename(original)
    workspace.path.write_bytes(b"unrelated")
    with error("unsafe_path"):
        workspace.snapshot()
    workspace.close()
    workspace.close()
    with error("closed"):
        workspace.snapshot()
