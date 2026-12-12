"""Full evidence survives integration-gate failure; exports contain every episode."""

import csv
import io
import json

import pytest

from agenteval import demo
from agenteval.__main__ import main
from agenteval.baseline import ScriptedController
from agenteval.evaluation import evaluate, public


def fixture_report():
    return evaluate(
        split="development",
        controller_factories={"model": ScriptedController, "scripted": ScriptedController},
    )


def test_fake_model_never_satisfies_integration_and_full_exports_survive(tmp_path, monkeypatch):
    report = fixture_report()
    monkeypatch.setattr(demo, "evaluate", lambda: report)
    monkeypatch.setenv("PROJECT100_EVIDENCE_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="integration evidence incomplete"):
        demo.run_demo()
    stored = json.loads((tmp_path / "model-evaluation.json").read_text())
    assert len(stored["episodes"]) == 4
    assert not stored["integration_checks"]["actual_model_inference_observed"]
    assert (
        len(list(csv.DictReader(io.StringIO((tmp_path / "model-evaluation.csv").read_text())))) == 4
    )


def test_cli_json_csv_exports_use_the_same_evaluation(tmp_path, monkeypatch, capsys):
    import agenteval.__main__ as cli

    report = fixture_report()
    calls = []

    def fake_evaluate(split):
        calls.append(split)
        return report

    monkeypatch.setattr(cli, "evaluate", fake_evaluate)
    json_path, csv_path = tmp_path / "report.json", tmp_path / "report.csv"
    assert (
        main(
            ["evaluate", "--split", "development", "--json", str(json_path), "--csv", str(csv_path)]
        )
        == 0
    )
    assert calls == ["development"]
    assert len(json.loads(json_path.read_text())["episodes"]) == 4
    assert len(list(csv.DictReader(io.StringIO(csv_path.read_text())))) == 4
    assert json.loads(capsys.readouterr().out)["split"] == "development"


def test_public_redaction_retains_model_token_counts():
    result = public(
        {
            "approval_token": "secret",
            "idempotency_key": "key",
            "generated_tokens": 9,
            "nested": [{"capability": "secret"}],
        }
    )
    assert "secret" not in json.dumps(result)
    assert result["generated_tokens"] == 9
