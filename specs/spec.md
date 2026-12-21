# forkserve — spec

An LLM inference server built for **agent workloads**: many concurrent sessions, long shared prefixes, and trajectories that **fork**. When an agent's sandbox forks, its KV cache forks too. Both branches share every cached token up to the fork point, and the scheduler runs sibling branches together. That makes tree search over agent actions cheap.

Project 1 of a three-layer stack (serving → branchable sandbox → adversarial verification harness).

**Ground rules:** correctness first (no perf work merges until logits match Hugging Face). Most dev runs on CPU with a tiny model; rent a GPU only for kernel integration and benchmarks. Every benchmark claim comes from a committed script. The code contracts in section 09 are fixed; changing one requires a decision record (section 12).

---

# 00 — Vision

## Problem

Agent workloads look nothing like chat:

- **Long shared prefixes.** System prompt, tool definitions and task context are often 2k–20k tokens, repeated across every call and every parallel agent.
- **Multi-turn growth.** Each step appends a tool result and re-sends the whole history.
- **Branching.** Tree search, best-of-N, RL rollouts and "what-if" safety tests fork one trajectory into many.
- **Many concurrent sessions.** Hundreds of agents, each mostly waiting on tools, then bursting.

General-purpose servers handle some of this (vLLM and SGLang both do prefix caching). But a fork is not a first-class operation in them, and the scheduler doesn't know which sequences are siblings.

## What we're building

An OpenAI-compatible inference server with three agent-native features:

1. **Sessions.** The server keeps a session's KV state between turns, so a new turn only prefills the new tokens.
2. **Fork.** `fork(session, at_token)` creates N child sessions that share KV blocks up to the fork point (copy-on-write after it). It's O(blocks) metadata work, with zero recompute.
3. **Sibling-aware scheduling.** Branches of the same parent are batched together, which keeps shared blocks hot and evicts whole dead subtrees first.

This becomes the serving layer for Project 2 (sandbox fork ⇒ KV fork) and Project 3 (red-team agent swarms).

## Non-goals

- Beating vLLM/SGLang on general chat serving.
- Writing custom CUDA kernels. Use existing paged-attention kernels (FlashInfer) and a pure-PyTorch reference.
- Multi-GPU tensor parallelism (stretch only).
- Supporting many model architectures. One family (Qwen/Llama-style decoder) is enough.
- Production auth, billing, or multi-node deployment.

## Success metrics

**Correctness (hard gates)**
- Logits match Hugging Face reference within tolerance (see section 07) for prefill and decode.
- **Fork equivalence:** greedy output from a forked child == greedy output from a fresh session given the same full prompt.
- All KV cache invariants hold under property-based and fuzz tests.

**Performance (on the branching agent workload in section 06)**
- ≥ 3× throughput vs our own server with prefix caching disabled.
- Prefix-cache hit rate ≥ 85% on the tree-search workload.
- Within 2× of SGLang throughput on the same hardware and model. Stretch: match or beat it on the fork-heavy workload.
- p99 inter-token latency doesn't regress by more than 25% when fork load is added.

**Learning (the real goal)**
- Tobby can whiteboard, without notes: paged attention, the block table, prefix-tree matching, copy-on-write forks, continuous batching, chunked prefill, and preemption.
- A public write-up with reproducible benchmarks.

---

# 01 — Architecture

## Components

```
 HTTP clients (agents, harnesses)
            │
   ┌────────▼─────────┐
   │  API server       │  FastAPI. OpenAI-compatible + /v1/sessions, /fork
   │  (api/)           │  Tokenizes, validates, returns streams
   └────────┬─────────┘
            │ Request / ForkRequest (async queue)
   ┌────────▼─────────┐
   │  Engine loop      │  Single thread owns all mutable state.
   │  (engine/)        │  One iteration = one model step.
   └──┬──────────┬────┘
      │          │
┌─────▼───┐  ┌───▼──────────────┐
│Scheduler│  │ KV cache manager │
│(sched/) │◄─┤ (kvcache/)       │  Block allocator + prefix tree
└────┬────┘  └───┬──────────────┘  + session/fork registry
     │ Batch     │ block tables
┌────▼───────────▼──┐
│  Model runner      │  Builds attention metadata, runs forward pass
│  (model/, attention/)│  Backends: torch reference, FlashInfer
└────────┬──────────┘
         │ logits
┌────────▼──────────┐
│  Sampler (sample/) │  greedy, temperature, top-p, seeded RNG per seq
└───────────────────┘
   + metrics/ (Prometheus counters, per-step trace log)
```

## The engine loop (one iteration)

1. Drain new requests and forks from the input queue. Forks are applied to the KV manager immediately, because they're metadata only.
2. `scheduler.schedule()` → a `Batch` under the token budget (prefill chunks + decode tokens).
3. `kv.allocate_for(batch)` → ensures blocks exist and copies-on-write any shared tail block about to be written. If it can't, the scheduler preempts (see section 04).
4. `runner.forward(batch)` → logits.
5. `sampler.sample(logits, batch)` → next tokens.
6. Append tokens to sequences, commit full blocks into the prefix tree, and stream tokens to clients.
7. Finished sequences release their blocks (refcount decrement). Blocks with refcount 0 stay in the tree as cached and evictable.

**Concurrency rule:** only the engine thread mutates scheduler and KV state. The API layer talks to it through queues. This removes a whole class of bugs, so don't optimize it away.

## Core objects

- **Sequence:** token ids, block table, sampling params, state (`WAITING | RUNNING | PREEMPTED | FINISHED`), `parent_id`, `fork_group_id`.
- **Session:** a named, persistent sequence that survives across turns until deleted or TTL-evicted.
- **Block:** fixed `BLOCK_SIZE` tokens of K/V for all layers; `refcount`, `hash`, `last_access`.
- **Fork group:** a set of sibling sequences forked from the same parent at the same point. The scheduler uses it.

## Repository layout (target)

```
forkserve/
  api/        server.py, schemas.py
  engine/     loop.py, sequence.py
  kvcache/    allocator.py, prefix_tree.py, manager.py
  sched/      scheduler.py, policies.py
  model/      qwen.py, loader.py
  attention/  base.py, torch_ref.py, flashinfer_backend.py
  sample/     sampler.py
  metrics/    metrics.py, trace.py
bench/        workloads/, run_bench.py, baselines/
tests/        unit/, correctness/, property/, fuzz/, gpu/
```

---

# 02 — API

All endpoints are JSON over HTTP. Streaming uses Server-Sent Events, the same shape as OpenAI's.

## Compatibility endpoints

- `POST /v1/completions` and `POST /v1/chat/completions`: OpenAI-compatible subset (`model`, `messages`/`prompt`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`, `n`).
- These are stateless. Prefix caching still applies automatically through the prefix tree.
- `n > 1` is implemented internally as a fork at the end of the prompt, so it shares the prompt's KV.

## Session endpoints (agent-native)

### `POST /v1/sessions`
Create a session.
```json
{ "model": "qwen-dev", "prompt": "...", "ttl_seconds": 600 }
→ { "session_id": "s_abc", "num_tokens": 4127 }
```
Prefills the prompt and keeps the KV state.

### `POST /v1/sessions/{id}/generate`
```json
{ "append": "<tool result text>", "max_tokens": 512, "temperature": 0.7, "seed": 1, "stream": true }
```
Appends tokens, prefills only the new ones, and generates. The generated tokens become part of the session.

### `POST /v1/sessions/{id}/fork`
```json
{ "at_token": 4127, "n": 4 }
→ { "children": ["s_abc.1", "s_abc.2", "s_abc.3", "s_abc.4"] }
```
- `at_token` defaults to the current length. Must be `0 < at_token ≤ len`.
- Children share every block below the fork point. The block containing `at_token` is shared and copied on the first write.
- The parent is still valid and may keep generating.
- Cost: O(number of blocks) metadata. **No recompute, ever.**

### `POST /v1/sessions/{id}/truncate`
`{ "to_token": 3900 }`. Rolls a session back, for "undo last action". Releases blocks past the point.

### `DELETE /v1/sessions/{id}`
Releases the session's references. Blocks stay cached until evicted.

### `GET /v1/sessions/{id}`
Returns length, block count, shared-block count, parent, children, last access.

## Ops endpoints

- `GET /metrics`: Prometheus format (see section 06 for the metric list).
- `GET /healthz`
- `POST /debug/check_invariants`: runs the full KV invariant check. Debug builds only.

## Errors

| Code | When |
|---|---|
| 400 | bad params, `at_token` out of range |
| 404 | unknown session |
| 409 | operation on a session that is currently generating (forks must wait for the step boundary; the API queues them, so this only fires on `truncate`) |
| 503 | KV memory exhausted and admission control rejects |

---

# 03 — KV cache manager

This is the heart of the project. Read it twice.

## Physical layout

- GPU memory holds a pool of `num_blocks` blocks. Each block stores K and V for `BLOCK_SIZE` tokens across all layers.
- Shape per layer: `[num_blocks, 2, BLOCK_SIZE, num_kv_heads, head_dim]` (match whatever the attention backend expects, and document it in ADR-0001).
- `BLOCK_SIZE = 16` by default. Configurable.
- `num_blocks` is computed at startup: (free GPU memory × `gpu_mem_fraction` − weights − activation reserve) / bytes per block.

## Logical structures

### Block allocator (`kvcache/allocator.py`)
- Free list of block ids, plus `refcount[block_id]`.
- `alloc() -> block_id`, `incref(id)`, `decref(id)`. Blocks never go straight back to the free list on refcount 0. They go to the **evictable set**, which the prefix tree owns.

### Block table (per sequence)
- `list[block_id]`: token `t` of the sequence lives in `block_table[t // BLOCK_SIZE]` at offset `t % BLOCK_SIZE`.
- Only the last block can be partially full.

### Prefix tree (`kvcache/prefix_tree.py`)
- A radix tree keyed on **full blocks of token ids**. Each edge is one block of `BLOCK_SIZE` tokens, and each node points to a physical block id.
- Lookup: walk the tree with the prompt's tokens block by block. Matched blocks are reused (incref), and the walk stops at the first miss or partial block.
- Insert: when a sequence fills a block, insert it under its parent node (if an identical node exists, dedupe: free the new block and point to the existing one).
- Only **full** blocks enter the tree. Partial tail blocks are private to their sequence (or shared via fork, below).

### Session and fork registry (`kvcache/manager.py`)
- Maps `session_id → Sequence`, tracks `parent_id` and `fork_group_id`.

## Fork

`fork(seq, at_token, n)`:
1. `k = at_token // BLOCK_SIZE`, `r = at_token % BLOCK_SIZE`.
2. Each child's block table = `seq.block_table[:k]` (+ the block at index `k` if `r > 0`).
3. `incref` every one of those blocks once per child.
4. Child token ids = `seq.tokens[:at_token]`.
5. If `r > 0`, the shared tail block is **partially full and shared**: the first child (or the parent) that writes into it must copy it first (copy-on-write).

### Copy-on-write rule
Before writing token position `t` into block `b`:
- if `refcount[b] > 1`: allocate `b'`, copy the first `t % BLOCK_SIZE` token slots of `b` into `b'` on device, `decref(b)`, replace `b` with `b'` in this sequence's block table, then write.
- else write in place.

This is done in `kv.allocate_for(batch)` **before** the forward pass. The copies are batched into one device kernel/`index_copy_` call per step.

## Eviction

- Evict only blocks with `refcount == 0` that are **leaves** of the prefix tree (evicting an inner node would orphan its children).
- Policy: LRU on `last_access`, with one twist. When a fork group finishes, its now-unreferenced private subtree gets `last_access = -inf` so it goes first. Dead branches of a tree search are the cheapest thing to drop.
- Sessions past their TTL are deleted (refs released) before eviction runs.

## Invariants (must be checked in debug mode and in property tests)

1. **Refcount accuracy:** `refcount[b]` == number of block tables containing `b` (counting duplicates).
2. **Conservation:** `free ∪ evictable ∪ referenced` == all blocks, and the three sets are pairwise disjoint.
3. **Tree consistency:** every tree node's block holds exactly the tokens on its edge. Every evictable block is a tree leaf.
4. **No write to shared:** no block with refcount > 1 is ever written during a forward pass.
5. **Table shape:** `len(block_table) == ceil(len(tokens) / BLOCK_SIZE)`.
6. **Fork equivalence:** K/V for positions `< at_token` in a child are bitwise identical to the parent's.

## Things to understand before merging (learning-log prompts)

- Why do only full blocks go in the tree?
- Why can't we evict an inner node with refcount 0?
- What breaks if copy-on-write happens *after* the forward pass?
- What's the memory cost of forking 16 children at a block boundary vs mid-block?

---

# 04 — Scheduler

## Model

Continuous batching: every engine step, the scheduler builds a new batch from running and waiting sequences under a **token budget** (`max_batch_tokens`, e.g. 8192) and a **sequence cap** (`max_num_seqs`, e.g. 256).

Each step mixes:
- **Decode:** 1 token for each running sequence.
- **Prefill chunks:** up to `prefill_chunk` tokens (e.g. 512) from waiting sequences, after the prefix-tree match removes cached tokens.

Chunked prefill keeps a 20k-token prompt from stalling every decode stream.

## Step algorithm (v1)

```
budget = max_batch_tokens
1. Add all RUNNING decode sequences (1 token each); stop at max_num_seqs.
2. Order WAITING/PREEMPTED by policy (below).
3. For each candidate:
     uncached = tokens not covered by prefix-tree match
     chunk = min(uncached_remaining, prefill_chunk, budget)
     if kv can reserve blocks for chunk (+1 decode block of headroom): add chunk
     else: break
4. If any RUNNING sequence can't get its next block: preempt (below), retry once.
```

## Policy (`sched/policies.py`)

Start with **FCFS + fork-group affinity**:
- Sequences in the same fork group are admitted together where possible. Siblings share blocks, so co-scheduling keeps those blocks referenced and prevents thrash.
- Ties are broken by most cached tokens first (cheapest prefill).

Pluggable interface so later policies can be added: priority classes, per-tenant fair share.

## Preemption

v1: **recompute**. Free the victim's private blocks and set it to `PREEMPTED`. On readmission its tokens re-prefill (and much of it will hit the prefix tree anyway, since shared blocks stay cached).
- Victim choice: the most recently admitted sequence not in a fork group that's currently decoding. Never preempt a sequence mid-copy-on-write.
- v2 (stretch): swap private blocks to CPU memory.

## Admission control

Reject new sessions with 503 when `free + evictable` blocks fall below a watermark (e.g. 5%). Never accept work you can't finish without thrashing.

## Things to understand before merging

- Why does chunked prefill improve p99 decode latency but can hurt time-to-first-token?
- Why is recompute preemption cheaper than it looks when prefix caching is on?
- What happens to throughput if fork siblings are scheduled far apart in time?

---

# 05 — Model runner

## Model support

- One decoder family: Qwen-style (RoPE, GQA, RMSNorm, SwiGLU). Same code path covers Llama-style models.
- **Dev model:** smallest Qwen instruct model (~0.5B). Runs on CPU for tests.
- **Tiny test model:** same architecture, 2 layers, random weights, tiny vocab. Generated by a script for fast unit tests.
- **Benchmark model:** a 7B-class model on one rented GPU (24–80 GB).
- Weights load from Hugging Face safetensors into our own module (don't wrap the HF model, since we need control over attention inputs).

## Forward pass inputs

The runner receives a flattened batch:
- `input_ids [T]`: all tokens in this step (prefill chunks + decode tokens) concatenated.
- `positions [T]`: absolute positions for RoPE.
- Attention metadata: per sequence, its block table, context length, and which slice of `input_ids` it owns.
- `slot_mapping [T]`: physical slot (block_id × BLOCK_SIZE + offset) where each new token's K/V gets written.

## Attention backends (`attention/`)

1. **`torch_ref`** (required first): gathers K/V from blocks with the block table, then runs `scaled_dot_product_attention` with a causal mask per sequence. Slow but obviously correct. It's the oracle for every test.
2. **`flashinfer`** (GPU): paged attention using FlashInfer's prefill/decode wrappers with our block tables as its page tables. Must match `torch_ref` within tolerance.

Backend is chosen by config. Every GPU test runs both and compares.

## Sampling

- Greedy, temperature, top-p, top-k, stop strings/tokens.
- Per-sequence seeded RNG so a forked child with the same seed is reproducible.
- Forked children get distinct seeds by default (`seed + child_index`) unless the caller sets them.

## Correctness targets

- Prefill + decode logits vs HF reference: max abs diff ≤ 1e-3 (fp32, CPU) and ≤ 5e-2 with matching argmax on ≥ 99.5% of positions (bf16, GPU).
- Greedy generation of 256 tokens matches HF `generate` exactly in fp32.

## Stretch

- CUDA graphs for decode steps.
- Speculative decoding (skip unless everything else is done).

---

# 06 — Benchmarks

Every number in the write-up comes from `bench/run_bench.py` with a committed config. Record hardware, model, dtype, versions, and git SHA in every result file.

## Workloads (`bench/workloads/`)

### W1 — Chat baseline
Independent single-turn requests, 512-token prompts, 256-token outputs, no sharing. Sanity check: we should be "not embarrassing" here, not winning.

### W2 — Multi-turn agent
- 64 concurrent agents, shared 4k-token system+tools prefix.
- Each runs 10 steps: generate ~200 tokens, then append a ~300-token synthetic "tool result".
- Agents wait 0.5–3 s (random) between steps to mimic tool latency.

### W3 — Tree search (the headline workload)
- Root: 4k-token shared prefix + 1k-token task.
- Branching factor `b = 4`, depth `d = 4`. Each node generates 128 tokens and then forks.
- Prune: at each level, keep the top 2 branches (random scoring), delete the rest.
- Run 8 trees concurrently.
- Sweep `b ∈ {2, 4, 8}` and fork point (block-aligned vs mid-block).

### W4 — Best-of-N rollouts
32 prompts × N=16 samples of 512 tokens, as used for RL rollouts and evals.

### W5 — Real traces (stretch)
Replay recorded agent trajectories (e.g. from running a coding agent on public tasks) with timing preserved.

## Systems compared

1. **forkserve** (all features on).
2. **forkserve-noprefix**: prefix tree and fork disabled. Everything recomputes. Isolates our gains.
3. **forkserve-nofork**: prefix tree on, but fork API replaced by re-sending the full prompt. Isolates the value of explicit fork plus sibling scheduling over automatic prefix matching.
4. **vLLM** with automatic prefix caching on.
5. **SGLang** (radix cache on).

Baselines 4 and 5 use the full-prompt resend pattern, since they have no fork API. Same model, dtype, GPU, and max memory fraction.

## Metrics

- Output tokens/s (system throughput); requests or tree-nodes completed per minute.
- TTFT p50/p99; inter-token latency p50/p99.
- Prefix-cache hit rate (tokens served from cache / prompt tokens).
- Prefill tokens actually computed (lower is better).
- Peak KV blocks in use; copy-on-write copies per step; evictions; preemptions.
- **Cost per completed tree** = GPU $/hr × wall time / trees. This is the number that matters for Project 3.

## Methodology

- Warm up for 30 s, then measure for 5 minutes or a fixed number of trees, whichever is longer.
- 3 runs per config; report median and range.
- Pin versions of baselines in `bench/baselines/README.md`.
- Plots: throughput vs branching factor; hit rate vs depth; latency CDFs.

---

# 07 — Testing

## Layers

| Layer | Where | Runs on | Purpose |
|---|---|---|---|
| Unit | `tests/unit/` | CPU | each module in isolation |
| Correctness | `tests/correctness/` | CPU (fp32), GPU (bf16) | match Hugging Face reference |
| Property | `tests/property/` | CPU | KV cache invariants under random ops |
| Fuzz | `tests/fuzz/` | CPU | scheduler + KV under random workloads |
| GPU integration | `tests/gpu/` | rented GPU | FlashInfer backend vs `torch_ref` |
| End-to-end | `tests/e2e/` | CPU, tiny model | HTTP API behaviour |

## Must-have tests

### Correctness
- `test_logits_match`: prefill and step-by-step decode logits vs HF for 5 prompts of varied length, including lengths that straddle block boundaries (15, 16, 17, 31, 33 tokens).
- `test_greedy_match`: 256-token greedy generation identical to HF in fp32.
- `test_chunked_prefill_equivalence`: prefilling in chunks of 1, 7, 64 and all-at-once gives the same logits.

### Fork
- `test_fork_equivalence`: for random prompts and fork points (block-aligned and mid-block), greedy continuation of a child == greedy continuation of a fresh session with the same tokens.
- `test_fork_isolation`: after a fork, generating in child A never changes child B's or the parent's tokens or K/V.
- `test_fork_memory`: forking N children at a block boundary allocates zero new blocks; mid-block allocates at most N on the first write.

### Property-based (Hypothesis)
Generate random sequences of operations (`create`, `append`, `generate k`, `fork n at t`, `truncate`, `delete`, `evict`) and after every op assert all invariants in section 03. Shrink failures to minimal reproductions and commit them as regression tests.

### Fuzz
Random W2/W3-style workloads with a tiny KV pool (to force eviction and preemption) for 10k steps. Assertions: no invariant violation, no deadlock (every request eventually finishes or is rejected), outputs still match the fork-equivalence oracle on sampled sequences.

## CI

- `pytest -m "not gpu"` on every PR (CPU, under ~5 minutes).
- GPU suite run manually before merging anything in `attention/` or `model/`, and before every benchmark run. Record the result in the PR.

---

# 08 — Milestones (≈6 weeks, Jan → early Feb)

Each week ends with an **exit check**: tests that must pass, plus a whiteboard explanation Tobby can give without notes. Don't start the next week until the exit check passes.

## Week 0 — Setup (2–3 days, can overlap with interview prep)
- Repo skeleton matching section 01; ruff, mypy, pytest, CI.
- Tiny random-weight test model script.
- Read: the vLLM PagedAttention paper and the SGLang RadixAttention paper (summaries in section 14).
- **Exit:** CI green on an empty test; you can explain why KV cache memory, not compute, limits batch size.

## Week 1 — Model + reference attention
- Qwen-style model in our own module, weights from safetensors.
- `torch_ref` attention with a contiguous (non-paged) KV cache first.
- Greedy sampler.
- **Exit:** `test_logits_match` and `test_greedy_match` pass on CPU. Explain RoPE, GQA, and why decode is memory-bandwidth-bound.

## Week 2 — Paged KV cache
- Block allocator, block tables, slot mapping; `torch_ref` reads from paged blocks.
- Single-sequence then multi-sequence.
- **Exit:** logits still match with `BLOCK_SIZE ∈ {1, 16}`; invariants 1, 2, 5 property-tested. Explain the block table and slot mapping.

## Week 3 — Engine loop + continuous batching + API
- Engine loop, scheduler v1 (FCFS, token budget, chunked prefill), recompute preemption.
- FastAPI server with OpenAI-compatible completions and streaming.
- **Exit:** e2e test with 32 concurrent requests on CPU; chunked-prefill equivalence passes; fuzz test with forced preemption runs 10k steps clean. Explain continuous batching and preemption.

## Week 4 — Prefix tree + sessions + fork (the core week)
- Radix prefix tree, dedupe on insert, LRU leaf eviction.
- Sessions API; fork with copy-on-write; truncate.
- Fork-group-aware scheduling and dead-subtree-first eviction.
- **Exit:** all fork tests and all 6 invariants pass under property tests. Explain every "things to understand" prompt in section 03.

## Week 5 — GPU backend + benchmarks
- FlashInfer backend; GPU correctness vs `torch_ref`.
- Benchmark harness and workloads W1–W4; run all five systems on one rented GPU.
- **Exit:** results committed with configs; success metrics from section 00 evaluated (honestly, including misses).

## Week 6 — Tuning + write-up
- Profile the top bottleneck found in week 5 and fix one or two things.
- Write-up: problem, design, the fork + sibling-scheduling idea, benchmarks, what didn't work.
- **Exit:** public post + repo README; a 10-minute talk you could give at a meetup.

## Buffer
If a week slips, cut in this order: W5 real traces → CUDA graphs → swap preemption → FlashInfer (benchmark only on `torch_ref` at small scale and say so in the write-up). **Never cut correctness tests.**

---

# 09 — Interfaces (source of truth)

Agents build against these signatures. Changing one requires an ADR.

```python
# forkserve/engine/sequence.py
from dataclasses import dataclass, field
from enum import Enum, auto


class SeqState(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED = auto()


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 = disabled
    seed: int | None = None
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class Sequence:
    seq_id: str
    tokens: list[int]  # prompt + generated, in order
    num_computed: int  # tokens whose K/V are in the cache
    block_table: list[int]
    params: SamplingParams
    state: SeqState = SeqState.WAITING
    parent_id: str | None = None
    fork_group_id: str | None = None
    is_session: bool = False
    last_access: float = 0.0
```

```python
# forkserve/kvcache/manager.py
class KVCacheManager:
    block_size: int

    def num_free_blocks(self) -> int: ...
    def num_evictable_blocks(self) -> int: ...

    def match_prefix(self, tokens: list[int]) -> tuple[list[int], int]:
        """Return (block_ids, num_matched_tokens) for the longest cached
        full-block prefix. Increfs returned blocks."""

    def reserve(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Ensure blocks exist for the next num_new_tokens, evicting if
        needed. Performs copy-on-write planning for shared tail blocks.
        Returns False (and changes nothing) if impossible."""

    def pending_copies(self) -> list[tuple[int, int, int]]:
        """(src_block, dst_block, num_slots) copies to run on device
        before the next forward pass. Clears the list."""

    def commit_full_blocks(self, seq: Sequence) -> None:
        """Insert newly filled blocks into the prefix tree (dedupe)."""

    def fork(self, seq: Sequence, at_token: int, n: int, fork_group_id: str) -> list[Sequence]: ...

    def truncate(self, seq: Sequence, to_token: int) -> None: ...
    def release(self, seq: Sequence) -> None: ...
    def check_invariants(self) -> None:
        """Raise AssertionError with a precise message on any violation."""
```

```python
# forkserve/sched/scheduler.py
@dataclass
class ScheduledSeq:
    seq: Sequence
    num_tokens: int  # tokens to compute this step (chunk or 1)
    is_prefill: bool


@dataclass
class Batch:
    items: list[ScheduledSeq]
    total_tokens: int


class Scheduler:
    def add(self, seq: Sequence) -> None: ...
    def schedule(self) -> Batch: ...
    def on_step_done(self, batch: Batch, finished: list[str]) -> None: ...
    def preempt(self, seq: Sequence) -> None: ...
```

```python
# forkserve/attention/base.py
@dataclass
class AttentionMetadata:
    seq_lens: list[int]  # total context per sequence after this step
    query_lens: list[int]  # tokens computed this step per sequence
    block_tables: list[list[int]]
    slot_mapping: "torch.Tensor"  # [T] int64


class AttentionBackend(Protocol):
    def forward(
        self,
        layer_idx: int,
        q: "torch.Tensor",
        k: "torch.Tensor",
        v: "torch.Tensor",
        kv_cache: "torch.Tensor",
        meta: AttentionMetadata,
    ) -> "torch.Tensor": ...
```

```python
# forkserve/model/runner.py
class ModelRunner:
    def forward(self, batch: Batch) -> "torch.Tensor":
        """Returns logits [num_seqs_in_batch, vocab] for the last token of
        each scheduled sequence. Runs pending KV copies first."""
```

```python
# forkserve/sample/sampler.py
class Sampler:
    def sample(self, logits: "torch.Tensor", batch: Batch) -> list[int]: ...
```

---

# 10 — Rules for coding agents


You are building `forkserve`, an inference server for agent workloads. Read this file fully before starting any task.

### Before you write code

1. Read the task card in section 11 and every spec it links to.
2. Read section 09. **These contracts are fixed.** If your task seems to need a contract change, stop and write the proposal in section 13. Don't change the interface.
3. Work only inside the files and modules your task card lists.

### While you write code

- Python 3.11+, PyTorch, type hints everywhere, `ruff` + `mypy --strict` clean.
- No new dependencies without listing them in the PR description with a reason.
- Every public function gets a docstring stating its invariants, not just its arguments.
- Keep functions small. Prefer obvious code over clever code: a human has to be able to explain it on a whiteboard.
- Never silently catch exceptions in the KV cache or scheduler. Invariant violations must crash loudly in debug mode (`FORKSERVE_DEBUG=1`).

### Tests (required to merge)

- Unit tests for everything you add, under `tests/` mirroring the source path.
- If you touch `kvcache/`, add or extend a property-based test (Hypothesis) for the invariants in section 03.
- If you touch `model/` or `attention/`, the logits-match test (`tests/correctness/test_logits_match.py`) must still pass.
- CPU-only tests must pass with `pytest -m "not gpu"`. GPU tests are marked `@pytest.mark.gpu`.

### PR description template

```
Task: T##
What changed:
Why this design (alternatives considered):
Invariants touched:
How it was tested:
Anything the human should understand before merging:
```

The last section matters most. If you made a non-obvious choice (data structure, algorithm, tradeoff), explain it there in plain language. The human merges only what they can explain.

### Review

- Code written by one model family is reviewed by the other (Claude ↔ Codex).
- The reviewer checks: contract compliance, invariant coverage, test quality, and whether the PR's "explain" section is actually true.

### Never

- Change section 09 or any file in `specs/` without an ADR.
- Disable or skip a failing test to get green.
- Add benchmark numbers to docs that don't come from a committed script.

---

# 11 — Task backlog


One card = one agent = one branch. **Owner** suggests which tool takes it (CC = Claude Code, CX = Codex). Don't run more than 2–3 cards in parallel (subscription limits).

Status: `todo | doing | review | done`

---

### T01 — Repo skeleton and CI · Week 0 · CX · todo
Create the layout in section 01, pyproject, ruff, mypy strict, pytest markers (`gpu`), GitHub Actions running `pytest -m "not gpu"`.
**Accept:** CI green; `mypy --strict forkserve` passes on stubs.

### T02 — Tiny test model generator · Week 0 · CX · todo
Script that writes a 2-layer Qwen-architecture model with random weights and a tiny tokenizer config to `tests/assets/`.
**Accept:** loads in HF `AutoModelForCausalLM`; under 10 MB.

### T03 — Qwen model module + loader · Week 1 · CC · todo
Spec sections: 05. Own implementation of embeddings, RoPE, GQA attention (calling an `AttentionBackend`), RMSNorm, SwiGLU, LM head; safetensors loader.
**Accept:** `test_logits_match` passes (contiguous cache) for the tiny model and the dev model on CPU.

### T04 — `torch_ref` attention, contiguous · Week 1 · CX · todo
**Accept:** matches `F.scaled_dot_product_attention` on random inputs; causal masking correct for multi-sequence batches.

### T05 — Greedy + seeded sampler · Week 1 · CX · todo
Spec sections: 05 (sampling). **Accept:** greedy match test passes; same seed ⇒ same tokens.

### T06 — Block allocator + block tables + slot mapping · Week 2 · CC · todo
Spec sections: 03 (physical layout, allocator, block table), 09. **Accept:** invariants 1, 2, 5 property-tested.

### T07 — Paged `torch_ref` attention · Week 2 · CX · todo
Reads K/V via block tables; writes via slot mapping. **Accept:** logits match with BLOCK_SIZE 1 and 16, prompts straddling boundaries.

### T08 — Engine loop + scheduler v1 + chunked prefill + recompute preemption · Week 3 · CC · todo
Spec sections: 01 (engine loop), 04. **Accept:** chunked-prefill equivalence; fuzz 10k steps with tiny pool, no violations or deadlocks.

### T09 — FastAPI server: completions + streaming · Week 3 · CX · todo
Spec sections: 02 (compatibility). **Accept:** e2e with 32 concurrent streaming clients on CPU; OpenAI Python client works against it.

### T10 — Prefix tree + dedupe + LRU leaf eviction · Week 4 · CC · todo
Spec sections: 03 (prefix tree, eviction). **Accept:** invariants 3 + all previous under property tests; hit-rate test on shared-prefix workload.

### T11 — Sessions, fork, copy-on-write, truncate · Week 4 · CC · todo
Spec sections: 02 (sessions), 03 (fork, CoW). **Accept:** all fork tests in 07; invariants 4 and 6.

### T12 — Fork-group scheduling + dead-subtree eviction · Week 4 · CX · todo
Spec sections: 04 (policy), 03 (eviction twist). **Accept:** on W3 (CPU, small), fewer evictions of live-branch blocks than plain LRU; measured and logged.

### T13 — FlashInfer backend · Week 5 · CC · todo
Spec sections: 05. **Accept:** GPU tests vs `torch_ref` within tolerance for prefill, decode, mixed batches.

### T14 — Benchmark harness + workloads W1–W4 · Week 5 · CX · todo
Spec sections: 06. **Accept:** one command runs a config against any OpenAI-compatible server and writes a results JSON with full environment info.

### T15 — Baseline runners (vLLM, SGLang) · Week 5 · CX · todo
Pinned versions; resend-full-prompt adapters for W3/W4. **Accept:** all five systems run W1 on the rented GPU.

### T16 — Metrics + trace log · Week 3–5 · CX · todo
Prometheus metrics listed in 06; per-step JSONL trace (batch composition, CoW copies, evictions). **Accept:** `/metrics` scrapes; trace viewer notebook plots a run.

---

# 12 — Decisions

## ADR-0001 — Initial stack

- **Status:** accepted
- **Date:** 2026-12-20

### Context
We need a stack that agents can build quickly, that runs mostly on CPU for cheap development, and that can reach credible GPU performance for benchmarks.

### Decision
- **Language:** Python 3.11+ with PyTorch. All perf-critical math lives in PyTorch ops or existing kernels.
- **Attention:** a pure-PyTorch paged reference (`torch_ref`) as the correctness oracle; FlashInfer for GPU performance. No custom CUDA kernels.
- **API:** FastAPI + uvicorn; SSE streaming.
- **Concurrency:** single engine thread owns all mutable state; asyncio queues to the API layer.
- **Preemption:** recompute first; swap is a stretch goal.
- **Block size:** 16 tokens by default.
- **KV layout:** follow FlashInfer's paged KV layout so the reference and fast backends share one cache tensor. Document the exact shape in section 03 when T07 lands.
- **Testing:** pytest + Hypothesis.

### Consequences
- Python overhead will cap small-batch decode speed. That's acceptable: the project's claims are about cache reuse and scheduling, not per-token overhead. CUDA graphs are the stretch fix.
- Using FlashInfer ties us to its page-table format; fine for this project.

### Can I explain it?
_(Tobby: fill in before Week 1 starts.)_

### Decision record template


- **Status:** proposed | accepted | superseded by ADR-YYYY
- **Date:**
- **Deciders:** Tobby (+ which agent proposed it)

#### Context
What problem forced a decision? Which spec or contract is affected?

#### Options considered
1. Option A: pros / cons
2. Option B: pros / cons

#### Decision
What we chose, in one paragraph.

#### Consequences
What gets easier, what gets harder, which specs/interfaces change.

#### Can I explain it?
One paragraph in Tobby's own words. If this is empty, the ADR isn't accepted.

---

# 13 — Open questions


Agents append here instead of changing contracts. Tobby resolves each one, then writes an ADR if a spec changes.

| # | Question | Raised by | Options | Status |
|---|---|---|---|---|
| Q1 | Should forks at mid-block eagerly copy the tail block for all children, or stay lazy (CoW on first write)? | spec | lazy (default), eager | open: benchmark both in W3 |
| Q2 | Session TTL default and whether TTL resets on fork | spec | 600 s, reset on any access | open |
| Q3 | Should `n > 1` on stateless completions create a hidden fork group for scheduling? | spec | yes / no | leaning yes |
| Q4 | Does the prefix tree need a per-model namespace if we ever serve two models? | spec | yes, key root by model id | deferred |
| Q5 | How much of the Project 2 sandbox snapshot ID should the session API carry (link sandbox fork ↔ KV fork)? | spec | opaque `external_ref` field on sessions | open: decide before Project 2 |

---

# 14 — Learning log


**Rule:** if an agent's PR contains a choice you can't explain, stop. Ask (Claude chat is cheapest), then write the answer here in your own words **before** merging.

### Template

```
### YYYY-MM-DD — <topic>
Came up in: T## / PR #
Question:
Answer (my words):
How I'd check it's true (test, paper, experiment):
Still fuzzy:
```

### Whiteboard checklist (tick when you can do it cold)

- [ ] Why KV cache memory limits batch size
- [ ] Why decode is memory-bandwidth-bound and prefill is compute-bound
- [ ] RoPE and GQA in one diagram each
- [ ] Block table + slot mapping, with a worked example
- [ ] PagedAttention: what problem it solves vs a contiguous cache
- [ ] Radix prefix tree lookup and insert
- [ ] Fork with copy-on-write, block-aligned vs mid-block
- [ ] Continuous batching vs static batching
- [ ] Chunked prefill: the TTFT vs ITL tradeoff
- [ ] Recompute vs swap preemption
- [ ] Why sibling-aware scheduling should beat plain prefix caching on tree search

### Reading (summarize each in 5 bullets here)

- [ ] PagedAttention / vLLM paper
- [ ] SGLang paper (RadixAttention)
- [ ] FlashAttention (v1 is enough for intuition)
- [ ] FlashInfer docs: paged KV and prefill/decode wrappers
- [ ] Orca paper (iteration-level scheduling)
