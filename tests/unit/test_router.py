"""The data-parallel router (hibana/launch/router.py): affinity keys, the routing policy, and requests through it."""
import asyncio
import json

from hibana.launch.router import PROMPT_STEP, Policy, Router, affinity_keys


def test_a_later_turn_finds_the_backend_of_the_earlier_one():
    first = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}]}
    later = {"messages": [*first["messages"], {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
    _, leave = affinity_keys("/v1/chat/completions", first)
    lookup, _ = affinity_keys("/v1/chat/completions", later)
    assert set(leave) & set(lookup)
    # another conversation under the same system prompt is not drawn to it
    other, _ = affinity_keys("/v1/chat/completions", {"messages": [first["messages"][0], {"role": "user", "content": "z"}]})
    assert not set(leave) & set(other)
    # tools are rendered ahead of the messages: other tools, another key
    tooled, _ = affinity_keys("/v1/chat/completions", {**later, "tools": [{"type": "function"}]})
    assert not set(leave) & set(tooled)


def test_a_longer_completion_prompt_finds_the_shorter_ones_backend():
    short = "x" * (PROMPT_STEP + 10)
    _, leave = affinity_keys("/v1/completions", {"prompt": short})
    lookup, _ = affinity_keys("/v1/completions", {"prompt": short + "y" * 5000})
    assert set(leave) & set(lookup)
    assert affinity_keys("/v1/completions", {"prompt": ""}) == ([], [])


def test_policy_keeps_affinity_within_its_slack_and_routes_around_dead_backends():
    p = Policy(3, slack=2)
    p.remember(["k"], 2)
    assert p.choose(["k"]) == 2
    p.inflight = [0, 0, 3]  # past the least loaded by more than the slack
    assert p.choose(["k"]) == 0
    p.inflight = [0, 0, 2]
    assert p.choose(["k"]) == 2
    p.healthy = [False, True, False]
    assert p.choose(["k"]) == 1 and p.choose([]) == 1


async def _fake(name: str, stream: bool = False, delay: float = 0.0):
    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length")), 0)
        body = await reader.readexactly(length) if length else b""
        if head.startswith(b"GET /health"):
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        elif stream:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            for part in (b"data: 1\n\n", b"data: 2\n\n"):
                writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                await writer.drain()
            writer.write(b"0\r\n\r\n")
        else:
            await asyncio.sleep(delay)
            out = json.dumps({"backend": name, "echo": json.loads(body) if body else None}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(out) + out)
        await writer.drain()
        writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _request(port: int, path: str, body: dict | None = None) -> tuple[int, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = json.dumps(body).encode() if body is not None else b""
    method = "POST" if body is not None else "GET"
    writer.write(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    head, _, rest = raw.partition(b"\r\n\r\n")
    return int(head.split(b" ")[1]), rest


async def _serve(router: Router) -> asyncio.Task:
    ready = asyncio.Event()
    task = asyncio.create_task(router.serve("127.0.0.1", 0, ready))
    await ready.wait()
    return task


def test_requests_through_the_router_stick_stream_and_survive_a_dead_backend():
    async def run():
        (a, pa), (b, pb), (c, pc) = await _fake("a"), await _fake("b"), await _fake("c", stream=True)
        router = Router([("127.0.0.1", pa), ("127.0.0.1", pb)], log=lambda *_: None)
        task = await _serve(router)
        conv = {"messages": [{"role": "user", "content": "hi"}]}
        status, body = await _request(router.port, "/v1/chat/completions", conv)
        first = json.loads(body)["backend"]
        assert status == 200 and json.loads(body)["echo"] == conv
        later = {"messages": [*conv["messages"], {"role": "assistant", "content": "yo"}, {"role": "user", "content": "more"}]}
        for _ in range(3):
            assert json.loads((await _request(router.port, "/v1/chat/completions", later))[1])["backend"] == first
        assert (await _request(router.port, "/health"))[0] == 200

        # the backend that served the conversation goes away: its next turn goes to the other one
        gone = a if first == "a" else b
        gone.close()
        await gone.wait_closed()
        status, body = await _request(router.port, "/v1/chat/completions", later)
        assert status == 200 and json.loads(body)["backend"] != first
        assert (await _request(router.port, "/health"))[0] == 503

        # a streamed response comes through whole
        streaming = Router([("127.0.0.1", pc)], log=lambda *_: None)
        stask = await _serve(streaming)
        status, body = await _request(streaming.port, "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "s"}], "stream": True})
        assert status == 200 and b"data: 1" in body and b"data: 2" in body and body.endswith(b"0\r\n\r\n")
        for t in (task, stask):
            t.cancel()
        for srv in (a, b, c):
            srv.close()
    asyncio.run(run())


def test_requests_arriving_together_spread_over_the_backends():
    async def run():
        (a, pa), (b, pb) = await _fake("a", delay=0.2), await _fake("b", delay=0.2)
        router = Router([("127.0.0.1", pa), ("127.0.0.1", pb)], log=lambda *_: None)
        task = await _serve(router)
        convs = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(4)]
        out = await asyncio.gather(*(_request(router.port, "/v1/chat/completions", c) for c in convs))
        served = [json.loads(body)["backend"] for _, body in out]
        assert sorted(served) == ["a", "a", "b", "b"]
        task.cancel()
        a.close()
        b.close()
    asyncio.run(run())
