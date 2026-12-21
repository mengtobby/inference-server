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

TTFT is the time from a request to its first output token. ITL is the time between successive output
tokens. Percentiles are interpolated over all observations in a repeat. Output tokens/s divides
completed output by wall time; tree nodes/minute counts generated nodes. Prefill tokens count the
prompt work actually computed. Cache hit rate is cached prompt tokens divided by prompt tokens,
using counter differences over the run. Peak referenced blocks is the server's lifetime high-water
mark. The report gives median and range over repeats; ratios compare only systems in one file.
CPU results show saved work, not GPU speed. The harness starts one process per selected system and stops
it even on errors. Each repeat uses `seed + repeat`, shared by all systems, to avoid replaying a
previous repeat's cached prompts. `concurrency` limits simultaneous generation requests in chat,
best-of-N, and tree workloads (default 64). Trees and siblings run concurrently up to that limit.
Configured `fork_offset` removes that many tokens from the end before forking.
