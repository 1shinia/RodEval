"""SSE synthetic chunk tests for TTFT (time to first output token).

The first SSE chunk may carry only the role delta (no generated content). That
role-only chunk must NOT establish TTFT; only a later chunk carrying observable
output (content, reasoning_content, ``reasoning``, tool-calls, or
reasoning_details) establishes TTFT.
"""
import asyncio
from unittest.mock import AsyncMock

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin


class _FakeContent:
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    async def iter_any(self):
        for c in self._chunks:
            yield c


class _FakeResponse:
    def __init__(self, chunks: list[bytes]):
        self.status = 200
        self.headers = {'Content-Type': 'text/event-stream'}
        self.content = _FakeContent(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    def post(self, url: str, data: str, headers: dict):  # sync: aiohttp.post() returns an async CM
        return _FakeResponse(self._chunks)


def _run(chunks: list[bytes]):
    plugin = DefaultApiPlugin(Arguments(url='http://test.local/v1', api='openai', model='test-model'))
    session = _FakeSession(chunks)
    return asyncio.run(plugin.process_request(session, 'http://test.local/v1', {}, {'messages': []}))


def test_role_only_first_chunk_is_not_ttft():
    role_only = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
    content = b'data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
    usage = b'data: {"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'

    data = _run([role_only, content, usage])

    assert data.success is True
    assert data.generated_text == 'Hello'
    # TTFT is recorded on the content chunk, not the role-only chunk.
    assert data.first_chunk_latency > 0.0
    # A single generated delta means no inter-chunk interval.
    assert data.inter_chunk_latency == []


def test_role_only_stream_without_content_has_no_ttft():
    # No output chunk at all: TTFT falls back to the full query latency.
    role_only = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
    usage = b'data: {"usage":{"prompt_tokens":5,"completion_tokens":0}}\n\n'

    data = _run([role_only, usage])

    assert data.success is True
    assert data.generated_text == ''
    assert data.first_chunk_latency == data.query_latency


def test_reasoning_content_is_ttft():
    reasoning = b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think..."}}]}\n\n'
    usage = b'data: {"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'

    data = _run([reasoning, usage])

    assert data.success is True
    assert data.generated_text == 'think...'
    assert data.first_chunk_latency > 0.0


def test_bare_reasoning_field_is_ttft():
    # Some providers use ``delta.reasoning`` instead of ``reasoning_content``.
    reasoning = b'data: {"choices":[{"index":0,"delta":{"reasoning":"think..."}}]}\n\n'
    usage = b'data: {"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\n'

    data = _run([reasoning, usage])

    assert data.success is True
    assert data.generated_text == 'think...'
    assert data.first_chunk_latency > 0.0


def test_multiple_content_chunks_produce_itl():
    c1 = b'data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
    c2 = b'data: {"choices":[{"index":0,"delta":{"content":" world"}}]}\n\n'
    c3 = b'data: {"choices":[{"index":0,"delta":{"content":"!"}}]}\n\n'
    usage = b'data: {"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'

    data = _run([c1, c2, c3, usage])

    assert data.generated_text == 'Hello world!'
    assert len(data.inter_chunk_latency) == 2
    assert all(x > 0 for x in data.inter_chunk_latency)
    assert data.first_chunk_latency > 0.0  # first chunk already carried content
