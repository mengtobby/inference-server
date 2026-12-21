"""Exercise a real socket with the official OpenAI client."""

import json
import re
import socket
import threading
import time
from pathlib import Path

import httpx
import openai
import uvicorn

from tests.e2e.helpers import client_at

pytest_plugins = ("tests.e2e.helpers",)


LONG = 240  # the tiny model allows 256 tokens in all


def output_tokens(url: str) -> float:
    """Tokens generated since the server started."""
    match = re.search(r"^forkserve_output_tokens_total (\S+)", httpx.get(url).text, re.M)
    assert match is not None
    return float(match[1])


def test_openai_client(tiny_checkpoint: Path) -> None:
    app = client_at(tiny_checkpoint).app
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("server did not start")
            time.sleep(0.01)
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="test")
        result = client.completions.create(
            model="forkserve", prompt="hello", max_tokens=3, temperature=0
        )
        assert result.choices[0].finish_reason == "length"
        chunks = list(
            client.completions.create(
                model="forkserve", prompt="hello", max_tokens=3, temperature=0, stream=True
            )
        )
        assert "".join(chunk.choices[0].text for chunk in chunks) == result.choices[0].text
        chat = client.chat.completions.create(
            model="forkserve",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=2,
            temperature=0,
        )
        assert chat.choices[0].message.role == "assistant"
        chat_chunks = list(
            client.chat.completions.create(
                model="forkserve",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=2,
                temperature=0,
                stream=True,
            )
        )
        assert chat_chunks[-1].choices[0].finish_reason == "length"
        url = f"http://127.0.0.1:{port}/metrics"
        produced = output_tokens(url)
        payload = json.dumps({"prompt": "hello", "max_tokens": LONG}).encode()
        disconnected = socket.create_connection(("127.0.0.1", port))
        disconnected.sendall(
            b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\nContent-Length: "
            + str(len(payload)).encode()
            + b"\r\n\r\n"
            + payload
        )
        with httpx.Client() as observer:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                snapshot = observer.get(f"http://127.0.0.1:{port}/metrics").text
                if "forkserve_running 1.0" in snapshot:
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("non-streaming request did not start")
            disconnected.close()
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                snapshot = observer.get(f"http://127.0.0.1:{port}/metrics").text
                if (
                    "forkserve_running 0.0" in snapshot
                    and "forkserve_referenced_blocks 0.0" in snapshot
                ):
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("non-streaming disconnect retained blocks")
        with httpx.stream(
            "POST",
            f"http://127.0.0.1:{port}/v1/completions",
            json={"prompt": "hello", "max_tokens": LONG, "stream": True},
        ) as stream:
            next(stream.iter_lines())
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            metrics = httpx.get(f"http://127.0.0.1:{port}/metrics").text
            if (
                "forkserve_running 0.0" in metrics
                and "forkserve_waiting 0.0" in metrics
                and "forkserve_referenced_blocks 0.0" in metrics
            ):
                break
            time.sleep(0.01)
        else:
            raise AssertionError("disconnected request remained active")
        # Both requests asked for LONG tokens. Far fewer means they were really stopped.
        assert output_tokens(url) - produced < LONG
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        listener.close()
        assert not thread.is_alive()
