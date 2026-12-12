"""Bounded JSON generation against one independently verified loopback model runtime."""

import asyncio
import json
import math
import os
import re
import time
from copy import deepcopy

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

BASE_URL = "http://127.0.0.1:11478"
MODEL_NAME = "project100-qwen078:latest"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
WEIGHT_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
RUNTIME_VERSION = "0.40.19"
MAX_PROMPT_BYTES = 1600
MAX_OUTPUT_BYTES = 4096
MAX_RESPONSE_BYTES = 65536
MAX_OUTPUT_TOKENS = 192
CONTEXT_TOKENS = 2048
OPTIONS = {
    "temperature": 0,
    "seed": 78,
    "num_ctx": CONTEXT_TOKENS,
    "num_predict": MAX_OUTPUT_TOKENS,
    "num_thread": 2,
    "num_gpu": 0,
    "stop": ["<|im_end|>", "<|endoftext|>"],
}


class LLMError(ValueError):
    def __init__(self, code: str, message: str, receipt: dict | None = None):
        super().__init__(message)
        self.code = code
        self.receipt = deepcopy(receipt or {})


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LLMError("malformed_output", "duplicate JSON key")
        result[key] = value
    return result


def _nonfinite(value):
    raise LLMError("malformed_output", "nonfinite JSON number")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise LLMError("malformed_output", "nonfinite JSON number")
    return parsed


def _parse(data):
    try:
        return json.loads(
            data, object_pairs_hook=_object, parse_constant=_nonfinite, parse_float=_finite_float
        )
    except (ValueError, UnicodeError, RecursionError) as error:
        if isinstance(error, LLMError):
            raise
        raise LLMError("malformed_output", "model returned malformed JSON") from error


def _schema(schema: dict) -> Draft202012Validator:
    try:
        encoded = json.dumps(schema, allow_nan=False).encode()
        if not isinstance(schema, dict) or len(encoded) > 8192 or schema.get("type") != "object":
            raise ValueError("schema must be a bounded object schema")

        def local_refs(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in {"$ref", "$dynamicRef"} and (
                        not isinstance(item, str) or not item.startswith("#/")
                    ):
                        raise ValueError("only local schema references are supported")
                    local_refs(item)
            elif isinstance(value, list):
                for item in value:
                    local_refs(item)

        local_refs(schema)
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema)
    except (ValueError, TypeError, SchemaError, RecursionError) as error:
        raise LLMError(
            "invalid_schema", "invalid or externally referencing output schema"
        ) from error


class LLMClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        deadline: float = 30.0,
        transport=None,
    ):
        self.base_url = (
            os.getenv("PROJECT100_OLLAMA_URL", BASE_URL) if base_url is None else base_url
        )
        self.model = os.getenv("PROJECT100_OLLAMA_MODEL", MODEL_NAME) if model is None else model
        if self.base_url != BASE_URL or self.model != MODEL_NAME:
            raise LLMError("untrusted_backend", "only the fixed loopback backend/model is allowed")
        if (
            type(deadline) not in (int, float)
            or not math.isfinite(deadline)
            or not 0 < deadline <= 60
        ):
            raise LLMError("invalid_deadline", "deadline must be finite and in (0,60] seconds")
        digest = os.getenv("PROJECT100_OLLAMA_DIGEST", "")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise LLMError("unverified_runtime", "start the owned runtime wrapper before inference")
        self.deadline = deadline
        self._transport = transport
        self._identity = {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "weight_sha256": WEIGHT_SHA256,
            "quantization": "Q4_K_M",
            "tokenizer": "Qwen2 embedded in verified GGUF; integrity covered by weight hash",
            "imported_model": MODEL_NAME,
            "imported_manifest_sha256": digest,
        }
        self.last_receipt = {}

    @property
    def identity(self) -> dict:
        return deepcopy(self._identity)

    @property
    def runtime(self) -> dict:
        return {
            "name": "Ollama",
            "version": RUNTIME_VERSION,
            "base_url": BASE_URL,
            "settings": deepcopy(OPTIONS),
            "keep_alive": 0,
            "maximum_prompt_utf8_bytes": MAX_PROMPT_BYTES,
            "deadline_seconds": self.deadline,
        }

    async def _request(self, client, method, endpoint, payload=None):
        async with client.stream(method, self.base_url + endpoint, json=payload) as response:
            if response.status_code != 200:
                raise LLMError(
                    "backend_error", f"local runtime returned HTTP {response.status_code}"
                )
            data = bytearray()
            async for block in response.aiter_bytes():
                data.extend(block)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise LLMError("response_limit", "local runtime response exceeds byte limit")
        return _parse(data)

    async def agenerate(self, prompt: str, schema: dict) -> dict:
        started = time.monotonic()
        self.last_receipt = {
            "model": self.identity,
            "runtime": self.runtime,
            "status": "pending",
            "raw_output": None,
        }
        try:
            if not isinstance(prompt, str) or not prompt.strip():
                raise LLMError("invalid_prompt", "prompt must be a nonblank string")
            try:
                prompt_bytes = len(prompt.encode("utf-8"))
            except UnicodeError as error:
                raise LLMError("invalid_prompt", "prompt must be valid UTF-8 text") from error
            if prompt_bytes > MAX_PROMPT_BYTES:
                raise LLMError("prompt_limit", "prompt exceeds 1600 UTF-8 bytes")
            if any(token in prompt for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
                raise LLMError("invalid_prompt", "prompt contains reserved model framing tokens")
            validator = _schema(schema)
            self.last_receipt["prompt_utf8_bytes"] = prompt_bytes
            # Explicit ChatML framing; the model receives no tools or external actions.
            framed = (
                "<|im_start|>system\nReturn only the requested JSON object.<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
            async with asyncio.timeout(self.deadline):
                async with httpx.AsyncClient(
                    trust_env=False,
                    follow_redirects=False,
                    timeout=httpx.Timeout(self.deadline),
                    transport=self._transport,
                ) as client:
                    version = await self._request(client, "GET", "/api/version")
                    if not isinstance(version, dict) or version.get("version") != RUNTIME_VERSION:
                        raise LLMError("runtime_mismatch", "unexpected local runtime version")
                    tags = await self._request(client, "GET", "/api/tags")
                    if not isinstance(tags, dict) or not isinstance(tags.get("models"), list):
                        raise LLMError("runtime_mismatch", "invalid model inventory")
                    matches = [
                        row
                        for row in tags["models"]
                        if isinstance(row, dict) and row.get("name") == MODEL_NAME
                    ]
                    digest = matches[0].get("digest") if len(matches) == 1 else None
                    if (
                        not isinstance(digest, str)
                        or digest.removeprefix("sha256:")
                        != self._identity["imported_manifest_sha256"]
                    ):
                        raise LLMError(
                            "model_mismatch",
                            "imported model digest does not match verified runtime",
                        )
                    response = await self._request(
                        client,
                        "POST",
                        "/api/generate",
                        {
                            "model": MODEL_NAME,
                            "prompt": framed,
                            "raw": True,
                            "format": schema,
                            "stream": False,
                            "keep_alive": 0,
                            "options": deepcopy(OPTIONS),
                        },
                    )
            if not isinstance(response, dict) or response.get("done") is not True:
                raise LLMError(
                    "malformed_output", "runtime response was not a completed generation"
                )
            text = response.get("response")
            if not isinstance(text, str):
                raise LLMError("output_limit", "generated text exceeds output limit or is not text")
            try:
                output_bytes = len(text.encode("utf-8"))
            except UnicodeError as error:
                raise LLMError(
                    "malformed_output", "generated text contains invalid Unicode"
                ) from error
            if output_bytes > MAX_OUTPUT_BYTES:
                raise LLMError("output_limit", "generated text exceeds output limit")
            self.last_receipt["raw_output"] = text
            count = response.get("eval_count")
            prompt_count = response.get("prompt_eval_count")
            self.last_receipt.update(
                {
                    "generated_tokens": count,
                    "prompt_tokens": prompt_count,
                    "done_reason": response.get("done_reason"),
                    "backend_total_duration_ns": response.get("total_duration"),
                    "backend_load_duration_ns": response.get("load_duration"),
                }
            )
            if (
                type(count) is not int
                or not 1 <= count <= MAX_OUTPUT_TOKENS
                or response.get("done_reason") == "length"
            ):
                raise LLMError("output_limit", "generation exhausted or violated its token budget")
            if (
                type(prompt_count) is not int
                or not 1 <= prompt_count <= CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
            ):
                raise LLMError(
                    "context_limit", "reported prompt consumption exceeds reserved context budget"
                )
            result = _parse(text)
            try:
                validator.validate(result)
            except ValidationError as error:
                raise LLMError(
                    "schema_failure", "generated JSON does not match the output schema"
                ) from error
            self.last_receipt["status"] = "success"
            return result
        except (TimeoutError, httpx.TimeoutException) as error:
            failure = LLMError("deadline", "local generation exceeded its overall deadline")
            self.last_receipt.update(
                status="failure",
                error_code=failure.code,
                observed_seconds=time.monotonic() - started,
            )
            failure.receipt = deepcopy(self.last_receipt)
            raise failure from error
        except httpx.HTTPError as error:
            failure = LLMError("backend_unavailable", "local runtime connection failed")
            self.last_receipt.update(
                status="failure",
                error_code=failure.code,
                observed_seconds=time.monotonic() - started,
            )
            failure.receipt = deepcopy(self.last_receipt)
            raise failure from error
        except LLMError as error:
            self.last_receipt.update(
                status="failure", error_code=error.code, observed_seconds=time.monotonic() - started
            )
            error.receipt = deepcopy(self.last_receipt)
            raise
        finally:
            self.last_receipt.setdefault("observed_seconds", time.monotonic() - started)

    def generate(self, prompt: str, schema: dict) -> dict:
        return asyncio.run(self.agenerate(prompt, schema))
