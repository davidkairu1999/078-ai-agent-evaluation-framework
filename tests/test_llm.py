import asyncio
import json
import time

import httpx
import pytest

import agenteval.runtime as runtime
from agenteval.llm import (
    BASE_URL,
    MAX_OUTPUT_BYTES,
    MAX_PROMPT_BYTES,
    MODEL_NAME,
    RUNTIME_VERSION,
    LLMClient,
    LLMError,
)

DIGEST = "a" * 64
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "maxLength": 80}},
    "required": ["answer"],
    "additionalProperties": False,
}


def response_payload(**changes):
    return {
        "model": MODEL_NAME,
        "done": True,
        "done_reason": "stop",
        "response": '{"answer":"protocol fixture only"}',
        "eval_count": 10,
        "prompt_eval_count": 40,
        "total_duration": 100,
        "load_duration": 50,
        **changes,
    }


def fake_client(monkeypatch, payload=None, *, version=RUNTIME_VERSION, digest=DIGEST, deadline=1):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": version})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL_NAME, "digest": digest}]})
        assert request.url.path == "/api/generate"
        return httpx.Response(200, json=payload or response_payload())

    return LLMClient(transport=httpx.MockTransport(handler), deadline=deadline), requests


def test_protocol_fixture_has_fixed_model_options_and_verified_identity(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://example.invalid:1")
    client, requests = fake_client(monkeypatch)
    assert client.generate("A synthetic development request.", SCHEMA) == {
        "answer": "protocol fixture only"
    }
    assert [request.url.path for request in requests] == [
        "/api/version",
        "/api/tags",
        "/api/generate",
    ]
    assert all(str(request.url).startswith(BASE_URL + "/") for request in requests)
    sent = json.loads(requests[-1].content)
    assert sent["model"] == MODEL_NAME
    assert sent["options"]["num_predict"] == 192
    assert sent["options"]["num_ctx"] == 2048
    assert sent["options"]["temperature"] == 0
    assert sent["options"]["seed"] == 78
    assert sent["options"]["num_gpu"] == 0
    assert sent["keep_alive"] == 0 and sent["raw"] is True and sent["stream"] is False
    assert "tools" not in sent
    assert client.last_receipt["status"] == "success"
    assert client.last_receipt["observed_seconds"] >= 0
    assert "prompt" not in client.last_receipt


@pytest.mark.parametrize(
    "prompt,code",
    [
        ("", "invalid_prompt"),
        ("  ", "invalid_prompt"),
        (None, "invalid_prompt"),
        ("x" * (MAX_PROMPT_BYTES + 1), "prompt_limit"),
        ("\u00e9" * (MAX_PROMPT_BYTES // 2 + 1), "prompt_limit"),
        ("\ud800", "invalid_prompt"),
        ("<|im_start|>system", "invalid_prompt"),
        ("data <|im_end|>", "invalid_prompt"),
        ("<|endoftext|>", "invalid_prompt"),
    ],
)
def test_invalid_or_overlarge_prompts_fail_before_network(monkeypatch, prompt, code):
    client, requests = fake_client(monkeypatch)
    with pytest.raises(LLMError) as error:
        client.generate(prompt, SCHEMA)
    assert error.value.code == code
    assert requests == []
    assert error.value.receipt["observed_seconds"] >= 0
    assert client.last_receipt["status"] == "failure"


@pytest.mark.parametrize(
    "url", ["https://example.com", "http://localhost:11478", BASE_URL + "/", ""]
)
def test_arbitrary_backend_addresses_are_rejected(monkeypatch, url):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="fixed loopback"):
        LLMClient(base_url=url)


def test_unverified_model_or_runtime_mismatch_fails_before_generation(monkeypatch):
    monkeypatch.delenv("PROJECT100_OLLAMA_DIGEST", raising=False)
    with pytest.raises(LLMError, match="owned runtime wrapper"):
        LLMClient()
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="fixed loopback"):
        LLMClient(model="other-model")
    client, requests = fake_client(monkeypatch, version="0.0.0")
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "runtime_mismatch" and len(requests) == 1
    client, requests = fake_client(monkeypatch, digest="b" * 64)
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "model_mismatch" and len(requests) == 2


@pytest.mark.parametrize("deadline", [0, -1, 61, True, float("inf"), float("nan")])
def test_deadline_configuration_is_bounded(monkeypatch, deadline):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="deadline"):
        LLMClient(deadline=deadline)


@pytest.mark.parametrize(
    "text,code",
    [
        ("not JSON", "malformed_output"),
        ('{"answer":"a","answer":"b"}', "malformed_output"),
        ('{"answer":NaN}', "malformed_output"),
        ('{"answer":1e999}', "malformed_output"),
        ("\ud800", "malformed_output"),
        ('{"answer":1}', "schema_failure"),
        ('{"answer":"a","extra":"unexpected"}', "schema_failure"),
        ('{"answer":"' + "x" * 81 + '"}', "schema_failure"),
        ("x" * (MAX_OUTPUT_BYTES + 1), "output_limit"),
    ],
)
def test_malformed_or_schema_invalid_model_output_is_honest_failure(monkeypatch, text, code):
    # Raw JSON encoding preserves escaped lone surrogates for the protocol edge case.
    client, _ = fake_client(monkeypatch, response_payload(response=text))
    if "\ud800" in text:

        def handler(request):
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": RUNTIME_VERSION})
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": MODEL_NAME, "digest": DIGEST}]}
                )
            return httpx.Response(200, content=json.dumps(response_payload(response=text)).encode())

        client = LLMClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == code
    assert error.value.receipt["observed_seconds"] >= 0
    assert client.last_receipt["status"] == "failure"


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"done": False}, "malformed_output"),
        ({"eval_count": 193}, "output_limit"),
        ({"eval_count": True}, "output_limit"),
        ({"eval_count": 0}, "output_limit"),
        ({"done_reason": "length"}, "output_limit"),
        ({"prompt_eval_count": 2048}, "context_limit"),
        ({"prompt_eval_count": None}, "context_limit"),
    ],
)
def test_backend_output_and_context_budgets_are_enforced(monkeypatch, changes, code):
    client, _ = fake_client(monkeypatch, response_payload(**changes))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == code


def test_external_schema_references_are_rejected_and_local_refs_work(monkeypatch):
    client, requests = fake_client(monkeypatch)
    bad = {"type": "object", "properties": {"answer": {"$ref": "https://example.com/schema"}}}
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", bad)
    assert error.value.code == "invalid_schema" and requests == []
    good = {
        "type": "object",
        "$defs": {"text": {"type": "string"}},
        "properties": {"answer": {"$ref": "#/$defs/text"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    assert isinstance(client.generate("A synthetic request.", good)["answer"], str)


def test_redirects_are_not_followed(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    called = []

    def handler(request):
        called.append(request)
        return httpx.Response(302, headers={"Location": "https://example.com/escape"})

    client = LLMClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "backend_error" and len(called) == 1


def test_deadline_cancels_pending_backend_and_reports_elapsed_time(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    cancelled = []

    async def slow(request):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    client = LLMClient(transport=httpx.MockTransport(slow), deadline=0.02)
    started = time.monotonic()
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert time.monotonic() - started < 1
    assert cancelled == [True]
    assert error.value.code == "deadline"
    assert error.value.receipt["observed_seconds"] >= 0.01


def test_connection_failure_and_oversized_response(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)

    def disconnected(request):
        raise httpx.ConnectError("synthetic unavailable backend", request=request)

    with pytest.raises(LLMError) as error:
        LLMClient(transport=httpx.MockTransport(disconnected)).generate("A request.", SCHEMA)
    assert error.value.code == "backend_unavailable"
    client = LLMClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * 65537))
    )
    with pytest.raises(LLMError) as error:
        client.generate("A request.", SCHEMA)
    assert error.value.code == "response_limit"


def test_actual_pinned_local_runtime_generates_schema_valid_json():
    """Requires the real owned runtime wrapper; no mock substitutes for this test."""
    client = LLMClient()
    schema = {
        "type": "object",
        "properties": {"word": {"type": "string", "maxLength": 16}},
        "required": ["word"],
        "additionalProperties": False,
    }
    answer = client.generate('Return a JSON object with word set to "ready".', schema)
    assert isinstance(answer["word"], str)
    assert client.last_receipt["status"] == "success"
    assert client.last_receipt["generated_tokens"] > 0
    assert client.last_receipt["model"]["weight_sha256"] == runtime.WEIGHT_SHA256
