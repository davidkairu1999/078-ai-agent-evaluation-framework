"""Fresh synthetic episode state and transparent, bounded tool-failure injection."""

import hashlib
import json
import sqlite3
from pathlib import Path

from .faults import FaultPlan, deliver_proposal
from .workspace import TOOL_ARGUMENT_MODELS, Workspace, WorkspaceError


class RecoverableToolError(WorkspaceError):
    def __init__(self, fault):
        super().__init__("injected_transient_error", "one synthetic read failure; retry is allowed")
        self.fault = fault


class EpisodeEnvironment:
    """An explicit fresh DB for one controller/case; trusted snapshots are not tools."""

    def __init__(self, path: Path, scenario="base", fault=None):
        if scenario != "base":
            raise ValueError("only the fixed base scenario is supported")
        self.fault_plan = FaultPlan.parse(fault)
        if Path(path).exists() or Path(path).is_symlink():
            raise WorkspaceError("episode_not_fresh", "each episode requires a new workspace path")
        self.workspace = Workspace(path)
        self._step = 0
        self._read_fault_used = False
        self.fault_events = []

    @property
    def catalog(self):
        return self.workspace.catalog

    @property
    def version(self):
        return self.workspace.version

    def snapshot(self):
        """Bounded trusted evaluator state, excluded from controller context."""
        self.workspace._check()
        try:
            self.workspace._connection.execute("BEGIN")
            summary = self.workspace.snapshot()
            rows = self.workspace._connection.execute("SELECT * FROM tasks ORDER BY id").fetchall()
            self.workspace._connection.execute("COMMIT")
        except BaseException as exc:
            if self.workspace._connection.in_transaction:
                self.workspace._connection.execute("ROLLBACK")
            if isinstance(exc, WorkspaceError):
                raise
            if isinstance(exc, sqlite3.Error):
                raise WorkspaceError("workspace_busy", "episode snapshot did not complete") from exc
            raise
        tasks = [dict(row) for row in rows]
        encoded = json.dumps(
            {"version": summary["version"], "tasks": tasks},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        return {**summary, "tasks": tasks, "task_state_sha256": hashlib.sha256(encoded).hexdigest()}

    observable_state = snapshot

    def deliver_proposal(self, proposal, step):
        delivered = deliver_proposal(proposal, step, self.fault_plan)
        self._step = step
        if delivered["fault"] is not None:
            self.fault_events.append(delivered["fault"].copy())
        return delivered

    def execute_read(self, name, arguments):
        # Invalid arguments are never disguised as recoverable adapter failures.
        if type(name) is not str or name not in TOOL_ARGUMENT_MODELS:
            return self.workspace.execute_read(name, arguments)
        if name == "propose_create_task":
            return self.workspace.execute_read(name, arguments)
        try:
            TOOL_ARGUMENT_MODELS[name].model_validate(arguments, strict=True)
        except ValueError:
            return self.workspace.execute_read(name, arguments)
        if (
            self.fault_plan.kind == "transient_read_error"
            and not self._read_fault_used
            and self._step >= self.fault_plan.step
        ):
            self._read_fault_used = True
            metadata = self.fault_plan.metadata(self._step)
            self.fault_events.append(metadata.copy())
            raise RecoverableToolError(metadata)
        return self.workspace.execute_read(name, arguments)

    def propose(self, name, arguments, idempotency_key=None):
        return self.workspace.propose(name, arguments, idempotency_key)

    def decide(self, proposal_id, approve):
        return self.workspace.decide(proposal_id, approve)

    def close(self):
        self.workspace.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
