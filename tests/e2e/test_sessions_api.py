"""Exercise session persistence, forking, and validation."""

from dataclasses import replace
from pathlib import Path

from forkserve.engine.sequence import SamplingParams
from tests.e2e.helpers import client_at

pytest_plugins = ("tests.e2e.helpers",)


def test_session_lifecycle(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        made = client.post("/v1/sessions", json={"prompt": "hello"})
        assert made.status_code == 200, made.text
        sid = made.json()["session_id"]
        turn = client.post(f"/v1/sessions/{sid}/generate", json={"max_tokens": 3})
        assert turn.status_code == 200, turn.text
        assert len(turn.json()["token_ids"]) == 3
        baseline = client.post(
            "/v1/completions", json={"prompt": "hello", "max_tokens": 6, "temperature": 0}
        ).json()
        baseline_ids = baseline["choices"][0]["token_ids"]
        tokenizer = client.app.state.tokenizer
        stop = tokenizer.decode(baseline_ids[:2])
        stopped = client.post("/v1/sessions", json={"prompt": "hello"}).json()["session_id"]
        stopped_turn = client.post(
            f"/v1/sessions/{stopped}/generate", json={"max_tokens": 6, "stop": stop}
        ).json()
        assert stopped_turn["finish_reason"] == "stop"
        assert len(stopped_turn["token_ids"]) == 2
        assert client.get(f"/v1/sessions/{stopped}").json()["length"] == stopped_turn["num_tokens"]
        children = client.post(f"/v1/sessions/{sid}/fork", json={"n": 2}).json()["children"]
        results = [
            client.post(f"/v1/sessions/{child}/generate", json={"max_tokens": 2}).json()
            for child in children
        ]
        assert results[0]["token_ids"] == results[1]["token_ids"]
        streaming = client.post(
            f"/v1/sessions/{children[0]}/generate", json={"max_tokens": 2, "stream": True}
        )
        assert "data: [DONE]" in streaming.text
        assert '"usage"' in streaming.text
        assert (
            client.post(f"/v1/sessions/{children[0]}/truncate", json={"to_token": 1}).json()[
                "num_tokens"
            ]
            == 1
        )
        full_prompt = tokenizer.encode("hello") + turn.json()["token_ids"]
        full = client.post(
            "/v1/completions", json={"prompt": full_prompt, "max_tokens": 2, "temperature": 0}
        ).json()
        assert results[0]["token_ids"] == full["choices"][0]["token_ids"]
        owner = client.app.state.owner
        rid = owner.call(
            lambda engine: engine.generate(sid, [], SamplingParams(max_tokens=100))
        ).result(timeout=10)
        try:
            conflict = client.post(f"/v1/sessions/{sid}/truncate", json={"to_token": 1})
            assert conflict.status_code == 409
            assert "error" in conflict.json()
        finally:
            owner.cancel(rid).result(timeout=10)
        assert (
            client.post(f"/v1/sessions/{sid}/generate", json={"ignore_eos": True}).status_code
            == 400
        )
        assert client.post(f"/v1/sessions/{sid}/truncate", json={"to_token": 0}).status_code == 400
        assert client.delete(f"/v1/sessions/{sid}").status_code == 200
        assert client.get(f"/v1/sessions/{sid}").status_code == 404
        owner = client.app.state.owner

        def limit_sessions(engine: object) -> None:
            engine.config = replace(engine.config, max_sessions=1)

        owner.call(limit_sessions).result(timeout=10)
        rejected = client.post("/v1/sessions", json={"prompt": "hello"})
        assert rejected.status_code == 503
        assert "error" in rejected.json()
