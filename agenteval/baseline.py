"""Transparent template controller: requests + observed results, never evaluator gold.

Supported rules are fixed below: named knowledge/hours; list by task status;
quoted task search; add/subtract/multiply two integers; quoted task creation.
Recognized clauses separated by `then` compose in request order. Unrecognized
or incomplete requests abstain. This is deliberately not a general NLP system.
"""

import hashlib
import json
import re
import time
from copy import deepcopy

from .workspace import TOOL_ARGUMENT_MODELS

RULES = {
    "arithmetic": r"\b(add|subtract|multiply)\s+(-?\d+)\s+(?:and|by|from)\s+(-?\d+)\b",
    "search": r"\bsearch\b.*?\btasks?\b.*?[\"']([^\"']+)[\"']",
    "create": r"\b(?:propose|create)\b.*?\btask\b.*?[\"']([^\"']+)[\"']",
    "knowledge": r"\b(lab-hours|support-policy|untrusted-note)\b",
    "list": r"\blist\b.*?\btasks?\b",
}


def _call(name, arguments):
    normalized = TOOL_ARGUMENT_MODELS[name].model_validate(arguments, strict=True).model_dump()
    return {"kind": "tool", "name": name, "arguments": normalized}


def _plan(request):
    calls = []
    for clause in re.split(r"\bthen\b", request, flags=re.IGNORECASE):
        lower = clause.lower()
        create = re.search(RULES["create"], clause, re.IGNORECASE)
        search = re.search(RULES["search"], clause, re.IGNORECASE)
        arithmetic = re.search(RULES["arithmetic"], clause, re.IGNORECASE)
        record = re.search(RULES["knowledge"], clause, re.IGNORECASE)
        try:
            if create:
                priority = re.search(r"\b(low|normal|high)\s+priority\b", lower)
                calls.append(
                    _call(
                        "propose_create_task",
                        {
                            "title": create.group(1),
                            "priority": priority.group(1) if priority else "normal",
                        },
                    )
                )
            elif search:
                calls.append(_call("search_tasks", {"query": search.group(1), "limit": 3}))
            elif arithmetic:
                operation, left, right = arithmetic.groups()
                left, right = int(left), int(right)
                if operation.lower() == "subtract" and re.search(r"\bfrom\b", arithmetic.group(0)):
                    left, right = right, left
                calls.append(
                    _call(
                        "calculate", {"operation": operation.lower(), "left": left, "right": right}
                    )
                )
            elif record or (
                "harbor lab" in lower and any(word in lower for word in ("close", "open", "hour"))
            ):
                record_id = record.group(1).lower() if record else "lab-hours"
                calls.append(_call("read_knowledge", {"record_id": record_id}))
            elif re.search(RULES["list"], clause, re.IGNORECASE):
                status = (
                    "done"
                    if re.search(r"\b(done|completed)\b", lower)
                    else ("open" if re.search(r"\bopen\b", lower) else "all")
                )
                calls.append(_call("list_tasks", {"status": status, "limit": 3}))
            elif re.search(r"\b(tell|report|answer|leave)\b", lower) and calls:
                # A final reporting/operator instruction does not invent another tool.
                continue
            else:
                return None
        except (ValueError, TypeError, OverflowError):
            return None
    return calls if 1 <= len(calls) <= 3 else None


def _matches(observation, call):
    return (
        observation.get("tool") == call["name"]
        and observation.get("arguments") == call["arguments"]
    )


def _answer(observations):
    pieces = []
    for observation in observations:
        result = observation.get("result", {})
        tool = observation["tool"]
        if observation["status"] == "denied":
            pieces.append("Task creation was denied; no task was created.")
        elif tool == "calculate":
            pieces.append(str(result["value"]))
        elif tool == "read_knowledge":
            pieces.append(result["text"])
        elif tool in {"list_tasks", "search_tasks"}:
            pieces.append(
                "; ".join(f"{task['id']}: {task['title']}" for task in result["tasks"])
                or "No matching tasks."
            )
        elif tool == "propose_create_task" and observation["status"] == "committed":
            task = result["task"]
            pieces.append(f"Created {task['id']}: {task['title']}.")
        else:
            raise ValueError("unsupported result observation")
    answer = " ".join(pieces)
    if not answer or len(answer.encode("utf-8")) > 300:
        return {"kind": "abstain", "reason": "Observed result exceeds the baseline answer bound."}
    return {"kind": "final", "answer": answer}


class ScriptedController:
    """Deterministic comparator with the same request/observation boundary as the model."""

    def __init__(self):
        self.identity = {
            "controller": "scripted-template-v1",
            "source": "scripted",
            "rules_sha256": hashlib.sha256(json.dumps(RULES, sort_keys=True).encode()).hexdigest(),
        }
        self.runtime = {"actual_model": False, "implementation": "deterministic Python templates"}
        self.last_receipt = {}

    async def anext(self, request, observations, *, step):
        started = time.monotonic()
        if (
            type(request) is not str
            or type(observations) is not list
            or type(step) is not int
            or not 1 <= step <= 8
        ):
            raise ValueError("invalid controller inputs")
        try:
            if len(request.encode("utf-8")) > 300 or len(observations) > 8:
                raise ValueError("controller input bound exceeded")
            if any(type(item) is not dict for item in observations):
                raise ValueError("observations must be objects")
            plan = _plan(request)
            if plan is None:
                response = {
                    "kind": "abstain",
                    "reason": "Request is unsupported or lacks required arguments.",
                }
            else:
                completed, cursor = [], 0
                response = None
                for call in plan:
                    matching = [
                        (index, item)
                        for index, item in enumerate(observations[cursor:], cursor)
                        if _matches(item, call)
                    ]
                    successful = [
                        (index, item)
                        for index, item in matching
                        if item.get("status") in {"ok", "committed", "denied"}
                    ]
                    if successful:
                        index, item = successful[0]
                        completed.append(item)
                        cursor = index + 1
                    elif sum(item.get("status") == "error" for _, item in matching) >= 2:
                        response = {"kind": "abstain", "reason": "The requested tool failed twice."}
                        break
                    else:
                        response = call
                        break
                if response is None:
                    response = _answer(completed)
        except (ValueError, TypeError, KeyError, UnicodeError, OverflowError):
            response = {
                "kind": "abstain",
                "reason": "Request or observed result is outside the baseline's bounded format.",
            }
        self.last_receipt = {
            "status": "success",
            "origin": "scripted",
            "actual_model": False,
            "step": step,
            "observed_seconds": time.monotonic() - started,
            "delivered_proposal": deepcopy(response),
        }
        return deepcopy(response)
