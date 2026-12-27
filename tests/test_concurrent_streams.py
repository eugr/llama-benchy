"""Loopback SSE test with controlled delivery order, no model or tokenizer."""
import asyncio
import json
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

from llama_benchy import client
from llama_benchy.results import BenchmarkResults


@pytest.mark.asyncio
async def test_staggered_stream_reporting(monkeypatch):
    # Release each token only once the client has seen its predecessor. Use a
    # synthetic client clock so the test is independent of machine load.
    clock = 0.0
    monkeypatch.setattr(client, 'time', SimpleNamespace(perf_counter=lambda: clock))
    received = {t: asyncio.Event() for t in (1, 4, 5, 6, 8)}
    progress = SimpleNamespace(tokens=lambda snippet, **kw: received[int(snippet)].set())

    async def serve(request):
        nonlocal clock
        body = await request.json()
        early = body['messages'][-1]['content'] == 'early'
        events = [(0, 1), (5, 6)] if early else [(1, 4), (4, 5), (6, 8)]
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        for before, t in events:
            if before:
                await received[before].wait()
            clock = float(t)
            data = {'choices': [{'delta': {'content': str(t)}, 'token_ids': [t]}]}
            await response.write(f'data: {json.dumps(data)}\n\n'.encode())
        await response.write(b'data: [DONE]\n\n')
        return response

    app = web.Application()
    app.router.add_post('/chat/completions', serve)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        llm = client.LLMClient(str(server.make_url('/')).rstrip('/'), 'test', 'mock')
        requests = [llm.run_generation(session, '', text, 3, True, progress=progress, request_id=i)
                    for i, text in enumerate(('early', 'late'))]
        batch = await asyncio.wait_for(asyncio.gather(*requests), timeout=5)

    assert [r.token_timestamps for r in batch] == [[1, 6], [4, 5, 8]]
    results = BenchmarkResults()
    results.add('mock', 1, 3, 0, 2, [batch], 0, 1)
    run = results.runs[0]
    assert run.batch_elapsed_ms.mean == 8000
    assert run.first_token_spread_ms.mean == 3000
    assert run.tg_overlap_ms.mean == 2000
    assert run.tg_overlap_throughput.mean == 1  # two tokens in (4, 6]
    assert run.tg_throughput.mean == pytest.approx(3 / 7)
