# Benchmark harness

Create a tiny model and run all three local variants:

```sh
python scripts/make_tiny_model.py bench/tiny-model
python -m bench.run_bench --config bench/configs/tiny-smoke.json --output results.json
python -m bench.report results.json
```

For the Qwen CPU configurations, use the default configured model or add `model_dir` to the JSON.
Use `--base-url URL --system forkserve-nofork` to run the resend adapter against an existing server.
The server must accept token-ID prompts and return token IDs in streaming responses; ordinary OpenAI-compatible servers do not necessarily
provide them. Forkserve-compatible `/metrics` is optional for external servers; unavailable counters
are recorded as null or omitted.

TTFT is the time from a generation request to its first output token. Chat creates each session
and generates in one call (`generate` on `POST /v1/sessions`), so its TTFT is timed from that call.
In the other workloads, a session's first generation also includes that session's creation time; a fork made before generation inherits
that time, so each child is charged the shared setup. Forking after generation adds no creation
time to the child. ITL is the time between successive output tokens. Percentiles are interpolated over all observations in a repeat. Output tokens/s divides
completed output by wall time; tree nodes/minute counts generated nodes. Prefill tokens count the
prompt work actually computed. Cache hit rate is one minus computed prefill tokens divided by the
sum of full prompt lengths submitted to generation calls, including each call's appended tokens.
This is a saved-work fraction using the same denominator for sessions and resend. Computed tokens
come from the server counter difference, so the rate is unavailable without that counter and may be
negative if extra prefill work, such as unused session creation or recomputation, exceeds the prompt
total. The separate cached-tokens counter retains the server's own accounting. Peak referenced blocks is the server's lifetime high-water
mark. The report gives median and range over repeats; ratios compare only systems in one file.
CPU results show saved work, not GPU speed. The harness starts one process per selected system and stops
it even on errors. Each repeat uses `seed + repeat`, shared by all systems, to avoid replaying a
previous repeat's cached prompts. `concurrency` limits simultaneous generation requests in chat,
agent, best-of-N, and tree workloads (default 64). Trees and siblings run concurrently up to that limit.
Configured `fork_offset` removes that many tokens from the end before forking.
Agents run independently: `tool_wait` is the time a tool call takes, either a fixed number of
seconds or a `[low, high]` range drawn from the seed. `temperature` (default 0) applies to every
generation; each one gets its own seed, derived from its position in the workload. The result file
stores outputs under the same position ("0.2:1" is the second turn of the third fork of the first
prompt), so systems can be compared output by output. The report's "Same output" column does that
against the first system in the file.

The fork-load workload (`cpu-fork-load.json`, and `cpu-fork-load-base.json` without the forks)
measures the spec's latency goal: p99 inter-token latency should get no more than 25% worse when
fork load is added. `streams` generations decode `stream_tokens` each, and only they are measured;
their prompts are all read before any of them starts. With `fork_load`, a second client keeps
forking a parent session `branching` ways beside them, and each child adds `tool_tokens` and
generates `output_tokens`. The goal compares `itl_p99` between the two result files.

A config's `scheduler` object (`max_batch_tokens`, `prefill_chunk`,
`prefill_budget_while_decoding`) is passed to local servers as flags. To try a value without
editing the config, add `--scheduler NAME=VALUE`; the value used is saved in the result file.
With `--base-url` the script cannot set them, so it refuses a config that has any: start that
server with the flags instead.

`python -m bench.step_cost --output FILE` times single engine steps on the real model: a few
decodes alone, and with prompt tokens added in slices of each size. It shows what one step of
prompt work costs every running generation.
