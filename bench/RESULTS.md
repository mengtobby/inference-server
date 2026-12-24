# CPU benchmark results

Qwen2.5-0.5B-Instruct, float32, on an 8-core Intel laptop CPU (Windows 11, PyTorch 2.15 CPU).
Produced on 2026-12-21 by `python -m bench.run_bench --config bench/configs/NAME.json` at commit
05e5f8b, with `repeats` raised from 3 to 5 in the tree and agent configs (the configs as committed
now). Raw results, including every generated token, are in [results/](results/); the tables come
from `python -m bench.report bench/results/*.json`.

Three systems run the same requests from the same seeds:

- **forkserve**: the session API. Agents and branches keep their cache and fork it.
- **forkserve-nofork**: the same server, but every request resends the full prompt; the prefix
  cache still finds the shared part.
- **forkserve-noprefix**: the same server with the prefix cache off, so all prompt work is redone.

"Ratio" is output tokens per second against forkserve-noprefix. "Same output" counts generations
whose tokens equal the first system's. Each figure is the median over repeats, with the range.

## Tree search (W3): 2 trees, branching 3, depth 3, keep 2, 512-token prompt, 5 repeats

| System | Output tokens/s | Prefill tokens | Ratio | Same output | Cache hit rate | Tree nodes/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forkserve | 18.44 (12.98–19.75) | 1084 | 4.30× | 160/160 | 93.6% | 138 |
| forkserve-nofork | 14.47 (9.37–17.52) | 1234 | 3.37× | 160/160 | 92.7% | 109 |
| forkserve-noprefix | 4.29 (3.34–4.68) | 16978 | 1.00× | 160/160 | 0% | 32 |

## Agents (W2): 4 agents, 3 steps, 32-token tool results, tool time 0.1–1 s, 5 repeats

| System | Output tokens/s | Prefill tokens | Ratio | Same output | Cache hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| forkserve | 8.51 (3.87–14.06) | 780 | 2.85× | 60/60 | 88.2% |
| forkserve-nofork | 8.62 (6.31–12.50) | 812 | 2.89× | 60/60 | 87.8% |
| forkserve-noprefix | 2.98 (2.23–3.87) | 6636 | 1.00× | 60/60 | 0% |

## Best-of-N (W4): 2 prompts × 8 samples, temperature 0.8, 3 repeats

| System | Output tokens/s | Prefill tokens | Ratio | Same output | Peak blocks in use |
| --- | ---: | ---: | ---: | ---: | ---: |
| forkserve | 9.27 (9.02–15.31) | 1024 | 2.64× | 48/48 | 40 |
| forkserve-nofork | 8.51 (8.21–9.20) | 1024 | 2.42× | 48/48 | 40 |
| forkserve-noprefix | 3.52 (3.36–4.31) | 8192 | 1.00× | 48/48 | 264 |

Sampled outputs match across systems because each sample's random numbers depend only on its seed
and position, not on batching.

## Chat (W1): 6 unrelated 512-token prompts, 4 at a time, 7 repeats

Measured on 2026-12-23 at commit 55f9f4f, where session mode creates each session and generates in
one call. The other sections are still from 05e5f8b.

| System | Output tokens/s | Prefill tokens | Ratio | Same output | TTFT p50 | ITL p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forkserve | 2.75 (2.11–3.31) | 3072 | 1.06× | 42/42 | 7.1 s (5.9–9.8) | 5.1 s (4.1–6.5) |
| forkserve-nofork | 2.77 (2.43–3.76) | 3072 | 1.07× | 42/42 | 7.1 s (5.3–8.7) | 5.0 s (3.6–6.2) |
| forkserve-noprefix | 2.59 (2.16–3.00) | 3072 | 1.00× | 42/42 | 8.0 s (6.7–9.2) | 5.6 s (4.8–6.2) |

Nothing is shared here, so there is no work to save, and the three systems are now within noise of
each other. Before 55f9f4f a session took two calls, create and then generate, and the median time
to first token was 14.1 s against 8.6 s (3 repeats at 05e5f8b). The cause: requests arrive a few
milliseconds apart, so the engine was usually in the middle of a step that read several other
prompts, about 4–5 s on this CPU, when the generate call arrived. A step cannot be interrupted, so
the call waited for that step to end. A one-shot request gets its first token from the step that
reads its prompt. Creating and generating in one call now does the same.

The ITL p99 of about 5 s in every system has the same root: a token that is due while a long
prefill step runs waits for the whole step.

## What these numbers do and don't show

- The spec's goals: at least 3× over no prefix cache on the branching workload (tree: 4.3×, agents:
  2.85×), and at least 85% cache hits on tree search (93.6%). Both measured here, on CPU only.
- Session forking and resending to a prefix cache save almost the same work at this scale
  (prefill 1084 vs 1234 tokens on the tree). Their throughput difference is inside the noise:
  with 3 repeats the order of the two was reversed. Separately, a profile of the engine alone
  found equal decode-step times (0.184 s each), almost all of it matrix multiplies.
- The laptop had other load (OneDrive sync used about one core), and all systems slowed together in
  some repeats; that is why the ranges are wide.
- On a GPU, prompt processing is much cheaper relative to decoding, so the ratios would differ.
  Comparisons with vLLM and SGLang, and the p99 inter-token latency goal under fork load, were not
  measured.
