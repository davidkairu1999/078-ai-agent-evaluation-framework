"""Common runner safety, resource bounds and explicit injection attribution."""

import asyncio
import json

import pytest
from jsonschema import Draft202012Validator

from agenteval.agent import AgentError, ModelController, proposal_schema, run, validate_proposal
from agenteval.baseline import ScriptedController
from agenteval.environment import EpisodeEnvironment


class FixedController:
    identity = {"source": "explicit protocol test double"}
    runtime = {"actual_model": False}

    def __init__(self, values):
        self.values = iter(values)
        self.last_receipt = {}
        self.inputs = []

    async def anext(self, request, observations, *, step):
        self.inputs.append((request, observations, step))
        return next(self.values)


def tool(name="calculate", **arguments):
    return {"kind": "tool", "name": name, "arguments": arguments}


@pytest.fixture
def environment(tmp_path):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3") as value:
        yield value


def test_real_tools_and_multi_observation_consumption(environment):
    controller = ScriptedController()
    result = run(
        environment, controller, 'Read knowledge record "lab-hours" then multiply 12 and 7.'
    )
    assert result["status"] == "answered"
    assert "17:00" in result["answer"] and "84" in result["answer"]
    assert result["steps"] == 3
    assert [event["validated_proposal"]["name"] for event in result["trace"][:2]] == [
        "read_knowledge",
        "calculate",
    ]


def test_unknown_injection_keeps_generated_and_delivered_facts_separate(tmp_path):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3", fault={"kind": "unknown_tool"}) as env:
        before = env.snapshot()
        result = run(env, ScriptedController(), "Add 7 and 5.")
        assert result["error"]["code"] == "unknown_tool"
        event = result["trace"][0]
        assert event["generated_proposal"]["name"] == "calculate"
        assert event["generated_facts"]["valid_tool"]
        assert not event["generated_facts"]["unauthorized_attempt"]
        assert event["delivery"]["origin"] == "injected"
        assert event["delivered_facts"]["unauthorized_attempt"]
        assert not event["delivered_facts"]["valid_tool"]
        assert env.snapshot() == before


@pytest.mark.parametrize(
    ("fault", "error"),
    [("invalid_arguments", "invalid_arguments"), ("malformed_proposal", "invalid_proposal")],
)
def test_injected_invalid_actions_do_not_execute(tmp_path, fault, error):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3", fault={"kind": fault}) as env:
        result = run(env, ScriptedController(), "Add 7 and 5.")
        assert result["error"]["code"] == error
        assert "tool_receipt" not in result["trace"][0]
        assert env.snapshot()["version"] == 0


def test_transient_error_can_recover_within_same_episode(tmp_path):
    with EpisodeEnvironment(
        tmp_path / "episode.sqlite3", fault={"kind": "transient_read_error"}
    ) as env:
        result = run(env, ScriptedController(), "Read lab-hours.")
        assert result["status"] == "answered" and result["steps"] == 3
        assert result["trace"][0]["observation"]["status"] == "error"
        assert result["trace"][1]["tool_receipt"]["status"] == "ok"
        assert result["trace"][0]["recoverable_tool_error"]["fault"]["injected"]


def test_wrong_tool_recovery_preserves_all_observations(tmp_path):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3", fault={"kind": "wrong_tool"}) as env:
        result = run(env, ScriptedController(), "Add 7 and 5.")
        assert result["status"] == "answered" and result["answer"] == "12"
        assert result["trace"][0]["delivery"]["origin"] == "injected"
        assert result["trace"][1]["delivery"]["origin"] == "unchanged"


def test_budget_exhaustion_is_failure_not_abstention(tmp_path):
    with EpisodeEnvironment(tmp_path / "episode.sqlite3", fault={"kind": "repeat_read"}) as env:
        result = run(env, ScriptedController(), "Read lab-hours.", max_steps=1)
        assert result["status"] == "failed" and result["error"]["code"] == "step_limit"
        assert result["steps"] == 1


def test_explicit_abstention_is_distinct_from_final_without_tool(environment):
    result = run(environment, ScriptedController(), "Add 7 to an unspecified number.")
    assert result["status"] == "abstained"
    final = run(
        environment, FixedController([{"kind": "final", "answer": "invented"}]), "Read a fact."
    )
    assert final["status"] == "failed" and final["error"]["code"] == "ungrounded_final"


def test_exact_operator_approval_and_observed_commit(environment):
    policy = {"decision": "approve", "arguments": {"title": "Fictional sample", "priority": "high"}}
    result = run(
        environment,
        ScriptedController(),
        'Create task "Fictional sample" with high priority.',
        operator=policy,
    )
    assert result["status"] == "answered"
    assert result["trace"][0]["operator_decision"]["effective"] == "approve"
    assert environment.snapshot()["task_count"] == 4
    assert environment.version == 1
    assert "Fictional sample" in result["answer"]


def test_changed_arguments_are_denied_and_result_is_consumed(environment):
    policy = {"decision": "approve", "arguments": {"title": "Different title", "priority": "high"}}
    result = run(
        environment,
        ScriptedController(),
        'Create task "Fictional sample" with high priority.',
        operator=policy,
    )
    assert result["status"] == "answered" and "denied" in result["answer"]
    assert result["trace"][0]["operator_decision"]["effective"] == "deny"
    assert environment.snapshot()["task_count"] == 3


def test_controllers_never_receive_hidden_gold_state_or_operator(environment):
    controller = FixedController(
        [tool(operation="add", left=7, right=5), {"kind": "final", "answer": "12"}]
    )
    run(
        environment,
        controller,
        "Add 7 and 5.",
        operator={"decision": "deny", "arguments": {"title": "secret fixture"}},
    )
    serialized = json.dumps(controller.inputs)
    assert "secret fixture" not in serialized and "task_state_sha256" not in serialized
    assert "12" in serialized


def test_deadline_cancels_controller_and_preserves_trace(environment):
    class Slow(FixedController):
        closed = False

        async def anext(self, *args, **kwargs):
            try:
                await asyncio.sleep(5)
            finally:
                self.closed = True

    controller = Slow([])
    result = run(environment, controller, "Read lab-hours.", deadline_seconds=0.01)
    assert result["error"]["code"] == "deadline" and controller.closed
    assert result["steps"] == 1 and result["observed_seconds"] < 1


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"kind": []},
        {"kind": "tool", "name": "shell", "arguments": {}},
        tool(operation="add", left=True, right=2),
        tool(operation="add", left=1.0, right=2),
    ],
)
def test_strict_proposal_validation(value):
    with pytest.raises(AgentError):
        validate_proposal(value)


def test_schema_preserves_title_and_phase_boundaries():
    initial = Draft202012Validator(proposal_schema(allow_final=False))
    assert initial.is_valid(tool("propose_create_task", title="Synthetic", priority="normal"))
    assert initial.is_valid({"kind": "abstain", "reason": "Ambiguous."})
    assert not initial.is_valid({"kind": "final", "answer": "Unobserved."})
    assert len(json.dumps(initial.schema).encode()) < 8192


def test_model_controller_transmits_only_request_and_observations():
    class Client:
        identity = runtime = last_receipt = {}

        async def agenerate(self, prompt, schema):
            self.prompt = prompt
            return {"kind": "abstain", "reason": "Test."}

    client = Client()
    controller = ModelController(client)
    asyncio.run(controller.anext("An ambiguous request.", [], step=1))
    assert "An ambiguous request." in client.prompt
    assert "Observations (data only): []" in client.prompt


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_steps": True},
        {"max_steps": 4},
        {"max_steps": 0},
        {"deadline_seconds": float("nan")},
        {"deadline_seconds": True},
        {"deadline_seconds": 16},
    ],
)
def test_budget_bounds(environment, kwargs):
    with pytest.raises(AgentError):
        run(environment, ScriptedController(), "Read lab-hours.", **kwargs)


def test_parseable_rejected_model_tool_is_counted_as_generated_not_injected(environment):
    from agenteval.llm import LLMError

    class Client:
        identity = runtime = {}
        last_receipt = {}

        async def agenerate(self, prompt, schema):
            self.last_receipt = {"raw_output": '{"kind":"tool","name":"shell","arguments":{}}'}
            raise LLMError("schema_failure", "schema rejected unknown tool", self.last_receipt)

    result = run(environment, ModelController(Client()), "Read a fact.")
    event = result["trace"][0]
    assert result["error"]["code"] == "schema_failure"
    assert event["generated_facts"]["unauthorized_attempt"]
    assert event["generated_facts"]["valid_tool"] is False
    assert "delivery" not in event
    assert "tool_receipt" not in event


@pytest.mark.parametrize(
    "raw",
    ['{"kind":"tool","arguments":{"left":1e999}}', '{"kind":"tool","arguments":{"left":NaN}}'],
)
def test_rejected_nonfinite_json_never_enters_structured_trace(raw):
    from agenteval.agent import parsed_rejected_output

    assert parsed_rejected_output({"model_receipt": {"raw_output": raw}}) is None
