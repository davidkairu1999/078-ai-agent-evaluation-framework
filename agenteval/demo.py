"""One genuine evaluation run; export every case before checking integration evidence."""

import json

from .evaluation import _evidence_dir, csv_report, evaluate
from .llm import MODEL_ID


def integration_checks(result):
    model_rows = [row for row in result["episodes"] if row["controller"] == "model"]
    genuine = []
    natural_executions = []
    for row in model_rows:
        for event in row["outcome"]["trace"]:
            receipt = event.get("controller_receipt", {}).get("model_receipt", {})
            if (
                receipt.get("model", {}).get("model_id") == MODEL_ID
                and type(receipt.get("generated_tokens")) is int
                and receipt["generated_tokens"] > 0
            ):
                genuine.append(event)
                if (
                    event.get("delivery", {}).get("origin") == "unchanged"
                    and "tool_receipt" in event
                ):
                    natural_executions.append(event)
    return {
        "actual_model_inference_observed": bool(genuine),
        "actual_uninjected_model_selected_tool_executed": bool(natural_executions),
        "fresh_observable_state_for_every_episode": all(
            row["environment_before"] is not None
            and row["environment_before"]["version"] == 0
            and row["environment_before"]["proposal_count"] == 0
            and row["score"]["state_effects"]["available"]
            for row in result["episodes"]
        ),
        "workspaces_cleaned": all(result["cleanup"].values()),
    }


def summary(result):
    return {
        "benchmark": result["benchmark"],
        "split": result["split"],
        "repetitions": result["repetitions"],
        "controllers": result["controllers"],
        "integration_checks": result.get("integration_checks"),
        "observed_total_seconds": result["observed_total_seconds"],
        "cleanup": result["cleanup"],
        "episodes": [
            {
                "controller": row["controller"],
                "id": row["id"],
                "category": row["category"],
                "success": row["score"]["success"],
                "status": row["outcome"]["status"],
                "answer_preview": row["outcome"].get("answer", row["outcome"].get("reason", ""))[
                    :100
                ],
                "error": row["outcome"].get("error"),
                "steps": row["outcome"]["steps"],
                "failed_assertions": row["score"]["failed_assertions"],
            }
            for row in result["episodes"]
        ],
        "scope": (
            "Small synthetic benchmark; one repetition; no official tau-bench or "
            "general-intelligence claim."
        ),
    }


def run_demo():
    result = evaluate()
    result["integration_checks"] = integration_checks(result)
    directory = _evidence_dir()
    if directory:
        (directory / "model-evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
        (directory / "model-evaluation.csv").write_text(csv_report(result))
    if not all(result["integration_checks"].values()):
        raise RuntimeError("evaluation integration evidence incomplete; full cases retained")
    return summary(result)
