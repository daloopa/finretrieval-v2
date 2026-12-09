"""Context-overflow HTTP 400s from the model under test are model failures (context_window)."""

import anthropic
import httpx
import openai
import pytest

from finretrieval_v2.harness.collection.collectors.harness.adapters.anthropic import AnthropicAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.base import (
    ContextWindowError,
    is_context_overflow,
)
from finretrieval_v2.harness.collection.collectors.harness.adapters.openai import OpenAIAdapter
from finretrieval_v2.harness.collection.collectors.harness.adapters.openrouter import OpenRouterAdapter
from finretrieval_v2.harness.collection.collectors.harness.types import ToolSpec

TOOLS = [ToolSpec(name="web_search", description="Search", parameters={"type": "object"})]

ANTHROPIC_CTX = {"type": "error", "error": {"type": "invalid_request_error",
                                            "message": "prompt is too long: 1000123 tokens > 1000000 maximum"}}
OPENAI_CTX = {"error": {"message": "Your input exceeds the context window of this model.",
                        "type": "invalid_request_error", "code": "context_length_exceeded"}}
OPENROUTER_CTX = {"error": {"message": "This endpoint's maximum context length is 163840 tokens. "
                                       "However, you requested about 170000 tokens.", "code": 400}}
OTHER_400 = {"error": {"message": "Invalid schema for function 'web_search'",
                       "type": "invalid_request_error", "code": "invalid_function_parameters"}}
ANTHROPIC_OTHER_400 = {"type": "error", "error": {"type": "invalid_request_error",
                                                  "message": "tools.0.input_schema: invalid"}}


def _http(status, body):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    )


def _anthropic(status, body):
    client = anthropic.AsyncAnthropic(api_key="t", max_retries=0, http_client=_http(status, body))
    return AnthropicAdapter("claude-opus-5-5", client=client)


def _openai(status, body):
    client = openai.AsyncOpenAI(api_key="t", max_retries=0, http_client=_http(status, body))
    return OpenAIAdapter("gpt-6-sol", client=client)


def _openrouter(status, body):
    client = openai.AsyncOpenAI(api_key="t", max_retries=0, http_client=_http(status, body),
                                base_url="https://openrouter.ai/api/v1")
    return OpenRouterAdapter("deepseek/deepseek-v4-flash-0731", client=client)


@pytest.mark.parametrize(("make", "body"), [
    (_anthropic, ANTHROPIC_CTX),
    (_openai, OPENAI_CTX),
    (_openrouter, OPENROUTER_CTX),
])
@pytest.mark.anyio
async def test_context_overflow_400_is_context_window_model_failure(make, body):
    adapter = make(400, body)

    with pytest.raises(ContextWindowError) as info:
        await adapter.start("SYSTEM", "q", TOOLS)

    assert info.value.failure_type == "context_window"
    assert str(info.value).startswith("context_window:")


@pytest.mark.parametrize(("make", "body", "exc"), [
    (_anthropic, ANTHROPIC_OTHER_400, anthropic.BadRequestError),
    (_openai, OTHER_400, openai.BadRequestError),
    (_openrouter, OTHER_400, openai.BadRequestError),
])
@pytest.mark.anyio
async def test_other_400s_keep_current_handling(make, body, exc):
    adapter = make(400, body)

    with pytest.raises(exc):
        await adapter.start("SYSTEM", "q", TOOLS)


@pytest.mark.parametrize("message", [
    "prompt is too long: 210000 tokens > 200000 maximum",
    "This model's maximum context length is 128000 tokens",
    "Your input exceeds the context window of this model.",
    "Request has too many tokens for this model",
    "input length exceeds the maximum context",
])
def test_is_context_overflow_message_patterns(message):
    err = openai.BadRequestError(
        message, response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
        body={"message": message},
    )
    assert is_context_overflow(err)


def test_is_context_overflow_by_code_and_rejects_other_errors():
    request = httpx.Request("POST", "http://x")
    by_code = openai.BadRequestError("bad", response=httpx.Response(400, request=request),
                                     body={"message": "bad", "code": "context_length_exceeded"})
    other = openai.BadRequestError("Invalid schema", response=httpx.Response(400, request=request),
                                   body={"message": "Invalid schema"})
    assert is_context_overflow(by_code)
    assert not is_context_overflow(other)
    assert not is_context_overflow(ValueError("context window"))
