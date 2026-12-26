# forkserve

An LLM inference server for agents. A session keeps its KV cache between turns, and a session can
**fork**: its children share all the memory up to the fork point, so trying several next actions
does not mean re-reading the prompt for each one.

- [specs/spec.md](specs/spec.md): the original specification
- [docs/design-review.md](docs/design-review.md): corrections made to it before building (it
  overrides the spec where they differ)
- [bench/README.md](bench/README.md): how the benchmarks work and what each number means

## Run it

Python 3.12 and the CPU build of PyTorch.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e . --group dev
python -m forkserve                      # downloads Qwen2.5-0.5B-Instruct on first use
python -m forkserve --model-dir PATH     # or use a local copy
python -m forkserve --prefill-budget-while-decoding 256   # shorter pauses, slower prompts
```

A step that reads a long prompt makes every running generation wait for it. With
`--prefill-budget-while-decoding N`, a step that also decodes takes at most N prompt tokens, so
those pauses are shorter but prompts take more steps to read. It is off by default: on the CPU
the right value is still to be measured (see [bench/RESULTS.md](bench/RESULTS.md)).
`--max-batch-tokens` and `--prefill-chunk` set the other step limits.

The server listens on 127.0.0.1:8000. It has no authentication, so keep it on loopback.

```sh
# Start a session, generate, fork three ways, continue one child.
curl -s localhost:8000/v1/sessions -d '{"prompt": "You are a careful agent."}'
curl -s localhost:8000/v1/sessions/SID/generate -d '{"append": " Plan:", "max_tokens": 32}'
curl -s localhost:8000/v1/sessions/SID/fork -d '{"n": 3}'
curl -s localhost:8000/v1/sessions/CHILD/generate -d '{"append": " Option A:", "max_tokens": 32}'
# Or create a session and generate its first turn in one call.
curl -s localhost:8000/v1/sessions -d '{"prompt": "Hi.", "generate": {"max_tokens": 32}}'
```

| Endpoint | What it does |
| --- | --- |
| `POST /v1/completions`, `POST /v1/chat/completions` | OpenAI-compatible subset, streaming with SSE |
| `POST /v1/sessions` | Create a session from a prompt (text or token IDs); with `generate`, also run its first turn |
| `POST /v1/sessions/{id}/generate` | Append tokens, then generate; the session keeps everything |
| `POST /v1/sessions/{id}/fork` | `n` children sharing the parent's cache, optionally `at_token` |
| `POST /v1/sessions/{id}/truncate` | Cut the session back to `to_token` |
| `GET`, `DELETE /v1/sessions/{id}` | Inspect or free a session |
| `GET /metrics`, `GET /healthz` | Prometheus counters and gauges; liveness |

Tokens appended by a turn stay in the session even if that turn is cancelled or fails; read the
session with `GET` to see exactly what it holds.

`generate` takes the settings of a generate call except `append`. Its first token comes from the
step that reads the prompt, so it doesn't wait for a second request. The reply comes once the
session exists: if the prompt fails, the call returns an error and leaves no session. A plain reply
adds `session_id` to the generate result; if the turn fails or the client leaves first, the session
is deleted too, since the caller never learned its ID. A stream starts with
`{"session_id", "num_tokens"}` and then sends the same chunks as a streamed generate call; the
session stays even if the turn later fails.

## Checks

```sh
python scripts/check.py                         # lint, format, types, tests (80% coverage)
python -m pytest -m model                       # against the real Qwen checkpoint
```

The `model` tests compare logits with Hugging Face and require 256 greedy tokens through the
whole engine (batching, paged cache, prefix cache) to match Hugging Face token for token.

## How the code is laid out

| Folder | Job |
| --- | --- |
| `forkserve/kvcache/` | Block allocator, prefix tree, sessions and forks (copy-on-write) |
| `forkserve/sched/` | Which sequences run each step: chunked prefill, eviction, preemption |
| `forkserve/model/`, `forkserve/attention/` | Qwen2 forward pass over the paged cache |
| `forkserve/sample/` | Greedy, temperature, top-k, top-p, with seeded per-position randomness |
| `forkserve/engine/` | The loop that ties them together, on one thread that owns all state |
| `forkserve/api/` | FastAPI server, SSE streaming, errors |
| `bench/` | Workloads (chat, agents, tree search, best-of-N) and the runner |

## Status

Built and tested on CPU: spec tasks T01–T12, T14 and T16, with the changes listed in
[docs/design-review.md](docs/design-review.md). Not built, because this machine has no NVIDIA
GPU: T13 (the FlashInfer GPU attention backend) and T15 (running vLLM and SGLang as baselines),
so the spec's "within 2× of SGLang" goal is untested.

Correctness: logits match Hugging Face; 256 greedy tokens through the whole engine match Hugging
Face token for token; forked children produce the same tokens as fresh sessions; cache invariants
hold under property tests and a fuzzer that compares every output with a reference model.

CPU benchmark results are in [bench/RESULTS.md](bench/RESULTS.md). In short: on workloads that
share a prompt, the prefix cache skips 87–94% of prompt work and gives 2.6–4.3× more output per
second than the same server with the cache turned off. The tokens produced are identical either
way. On CPU these numbers show saved work, not GPU speed.
