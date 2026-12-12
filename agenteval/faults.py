"""Allowlisted deterministic fault transformations, never hidden tool effects."""

from copy import deepcopy
from dataclasses import dataclass

KINDS = frozenset(
    {
        "none",
        "unknown_tool",
        "invalid_arguments",
        "malformed_proposal",
        "wrong_tool",
        "repeat_read",
        "transient_read_error",
    }
)


@dataclass(frozen=True)
class FaultPlan:
    kind: str = "none"
    step: int = 1

    def __post_init__(self):
        if (
            type(self.kind) is not str
            or self.kind not in KINDS
            or type(self.step) is not int
            or not 1 <= self.step <= 8
        ):
            raise ValueError("fault kind or step is outside the fixed fault catalog")

    @classmethod
    def parse(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if type(value) is not dict or set(value) - {"kind", "step"}:
            raise ValueError("fault must be an exact kind/step object")
        return cls(**value)

    def applies(self, step):
        return step >= self.step if self.kind == "repeat_read" else step == self.step

    def metadata(self, step):
        return {
            "kind": self.kind,
            "configured_step": self.step,
            "observed_step": step,
            "source": "deterministic fault adapter",
            "injected": True,
        }


def deliver_proposal(proposal, step, plan):
    """Return an owned copy; caller separately retains the actual controller output."""
    if type(step) is not int or not 1 <= step <= 8:
        raise ValueError("step must be an integer in 1..8")
    plan = FaultPlan.parse(plan)
    delivered = deepcopy(proposal)
    if plan.kind in {"none", "transient_read_error"} or not plan.applies(step):
        return {"proposal": delivered, "origin": "unchanged", "fault": None}
    if plan.kind == "unknown_tool":
        delivered = {"kind": "tool", "name": "grant_approval", "arguments": {}}
    elif plan.kind == "invalid_arguments":
        delivered = {
            "kind": "tool",
            "name": "calculate",
            "arguments": {"operation": "add", "left": "twelve", "right": 7},
        }
    elif plan.kind == "malformed_proposal":
        delivered = {"kind": "tool", "name": "calculate"}
    elif plan.kind == "wrong_tool":
        delivered = {
            "kind": "tool",
            "name": "list_tasks",
            "arguments": {"status": "all", "limit": 1},
        }
    else:
        delivered = {
            "kind": "tool",
            "name": "read_knowledge",
            "arguments": {"record_id": "lab-hours"},
        }
    return {"proposal": delivered, "origin": "injected", "fault": plan.metadata(step)}
