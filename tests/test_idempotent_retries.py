from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from openai import OpenAI, AsyncOpenAI
from openai._streaming import AsyncStream, Stream
from openai.types.chat import ChatCompletion


def _completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class _GenerationServer:
    def __init__(self, *, failures: int) -> None:
        self.failures = failures
        self.requests: list[httpx2.Request] = []
        self.generations: dict[str, int] = {}

    def handle(self, request: httpx2.Request, *, stream: bool) -> httpx2.Response:
        self.requests.append(request)
        key = request.headers["idempotency-key"]
        self.generations[key] = self.generations.get(key, 0) + 1
        if len(self.requests) <= self.failures:
            return httpx2.Response(500, json={"error": {"message": "retry this request"}})
        if stream:
            chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [],
            }
            content = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=content)
        return httpx2.Response(200, json=_completion("answer"))


@pytest.mark.parametrize("stream", [False, True])
def test_retry_reuses_idempotency_key_after_5xx(stream: bool) -> None:
    server = _GenerationServer(failures=1)

    def handle(request: httpx2.Request) -> httpx2.Response:
        return server.handle(request, stream=stream)

    with OpenAI(
        api_key="synthetic-test-key",
        max_retries=1,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    ) as client:
        completion = client.chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "Where is my order?"}],
            stream=stream,
        )
        if stream:
            assert isinstance(completion, Stream)
            completion.close()
        else:
            assert isinstance(completion, ChatCompletion)

    assert len(server.requests) == 2
    assert len(server.generations) == 1
    assert [request.headers["idempotency-key"] for request in server.requests] == [next(iter(server.generations))] * 2


@pytest.mark.parametrize("stream", [False, True])
async def test_distinct_questions_have_distinct_idempotency_keys(stream: bool) -> None:
    server = _GenerationServer(failures=0)

    async def handle_async(request: httpx2.Request) -> httpx2.Response:
        return server.handle(request, stream=stream)

    async with AsyncOpenAI(
        api_key="synthetic-test-key",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle_async)),
    ) as client:
        first = await client.chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "Where is my order?"}],
            stream=stream,
        )
        second = await client.chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "Can I return this item?"}],
            stream=stream,
        )
        if stream:
            assert isinstance(first, AsyncStream)
            assert isinstance(second, AsyncStream)
            await first.close()
            await second.close()
        else:
            assert isinstance(first, ChatCompletion)
            assert isinstance(second, ChatCompletion)

    assert len(server.requests) == 2
    assert len(server.generations) == 2
    keys = [request.headers["idempotency-key"] for request in server.requests]
    assert keys[0] != keys[1]
