# Design review of the spec

Done before any code was written. The spec's core idea is sound: blocks, a prefix tree, and
copy-on-write forks are the right tools. This review found **seven places where following the spec
literally would give wrong behaviour**, and **six places where a better design was available**.

These are the corrections the code follows. Where this file and [specs/spec.md](../specs/spec.md)
disagree, this file wins. Together they form ADR-0002 (see the end).

**Words used below.** *K/V* is the per-token memory a model keeps so it does not have to re-read
old tokens. A *block* holds the K/V of 16 tokens. A block's *refcount* is how many sequences use it.
The *tree* remembers finished full blocks so that later prompts can reuse them.

## Bugs in the spec

### B1. Writing in place can corrupt the tree
- **Spec:** copy a block before writing only if its refcount is above 1.
- **Problem:** fork in the middle of a full block, then delete the parent. The refcount falls to 1,
  so the child writes in place. But the tree still lists that block under its *old* tokens. A later
  prompt that matches the old tokens silently gets the wrong K/V. Truncate has the same problem.
- **Fix:** a block in the tree is *sealed*. Copy before writing if the block is shared **or sealed**.

### B2. A forked child has K/V but nothing to sample from
- **Spec:** a fork needs "no recompute, ever".
- **Problem:** to choose the next token you need the model's *output* (logits) for the last token.
  K/V does not contain that. The same happens when a whole prompt is already cached.
- **Fix:** *replay*. Run only the last token again, reading the cache and writing nothing (its slot
  is `-1`). This costs one token, allocates no block, and triggers no copy. Many servers instead
  drop and recompute the final cached block.

### B3. Partial blocks would leak
- **Spec:** a block with refcount 0 always goes to the evictable set, which the tree owns.
- **Problem:** a partly filled last block is never in the tree, so nothing could ever free it.
- **Fix:** sealed blocks become *cached*; unsealed blocks go straight back to the free list.

### B4. "Every evictable block is a leaf" contradicts "free + evictable + referenced = all"
- **Problem:** when a session ends, its whole chain has refcount 0, but only the last block is a leaf.
- **Fix:** `cached` means refcount 0 and in the tree, at any depth. Only cached *leaves* may be
  evicted next, and removing one can expose its parent. All cached blocks can eventually be
  reclaimed, because a block in use always has its parent in use too (checked as invariant 7).

### B5. Block-table length is defined on the wrong count
- **Spec:** `len(block_table) == ceil(len(tokens) / BLOCK_SIZE)`.
- **Problem:** false for waiting requests, half-finished prefills, and the newest sampled token,
  whose K/V has not been computed yet.
- **Fix:** use `num_computed` in place of `len(tokens)`, checked between steps.

### B6. Preemption can deadlock
- **Spec:** the victim must not be in a fork group that is decoding.
- **Problem:** in a tree search *every* sequence is in one, so there is no victim and no progress.
- **Fix:** that rule is a preference, not a ban. A request that could never fit is rejected up front.

### B7. Idle sessions can pin all of memory
- **Problem:** agents spend most of their time waiting on tools, yet each idle session holds its
  blocks until its TTL. Enough idle agents block every active one.
- **Fix:** *parking*. Under pressure the longest-idle session drops its claim on its blocks but
  keeps its token list. The blocks stay cached, so on its next turn it usually gets most of them
  back. Order of sacrifice: evict cached blocks, park idle sessions, take blocks from waiting
  sequences, and only then preempt running ones.

## Better designs adopted

### I1. Compute a shared prefix once, even when requests arrive together
64 agents that start at once with the same 4k prompt all miss the cache, so all 64 would compute it.
The scheduler lets one *leader* compute a block while the *followers* skip that step, then pick the
block up from the tree. Prefix matching is therefore repeated during prefill, not only at admission.

### I2. Drop dead branches as soon as they die
The spec waits for the whole fork group to finish. Tree search prunes branches while their siblings
live on, so deleting a session marks its private blocks *cold* (evicted first) immediately. A
block is private while only the session that sealed it has used it: a fork, a sibling that
computed the same tokens, or a request that matched it makes it shared, and shared blocks are never
marked. Each block is named by a hash of its whole path (its parent's name and its own tokens).
A parent and everything forked from it, at any depth, share one set of the names of every path
they forked, so a block any of them seals later on one of those paths is shared from the start,
even after truncating and growing the same tokens again; a path no fork took is private. A fork
keeps its paths in the set while at least two of its members (the parent and its children) are
alive. When a sequence ends, the forks it leaves with one member end, the others go on without it,
and one new fork links what it joined: it holds only the paths at least two of its groups hold
(one member of each fork still alive, and the last member of each ended fork), and takes in each
group that holds any of them. So the relatives it linked
(siblings whose parent ended, or a grandparent and grandchild whose middle ended) still share their
prefix. Forks link sequences without cycles, so there are always fewer forks than live sequences:
a session forked and rewound again and again holds only the paths of forks still alive, at 8 bytes
a path. A fork's paths stay counted while two of its members live, even after they rewind below
them, which only delays evicting those blocks. Sessions keep these sets through
a cache rebuilt after a failure; requests that were dropped lose theirs. Each sequence's
list of private blocks loses a block as soon as it is shared, evicted or removed, so it is never
larger than the cache. Branches the session left
behind by truncating are its own and go cold with it, even below a block that is shared; marking
walks only the blocks the session sealed, leaf first, so it takes time in proportion to them.
Requests that merely finish are not cold, because a chat often continues from them.

### I3. Random numbers that survive forks and preemption
Each random draw is a pure function of `(seed, position)`. There is no generator state to copy on a
fork or to rewind after a preemption, so the same seed always gives the same text.

### I4. `n > 1` samples every child from one set of logits
The prompt runs once, forks, and every child draws its first token from the same output row. No
replay is needed. The children form a fork group (this answers Q3: yes).

### I5. The tree compares real tokens, not hashes
Each edge is the actual tuple of 16 token ids. Two different prompts can never collide, which would
leak one user's context to another.

### I6. Reuse the tested model code
Config, weight loading, RoPE, normalisation and MLP are ported from the author's earlier
`llm-inference-engine`, where they already matched Hugging Face.

### I7. A request that produces NaN or infinity fails alone
Before a step is committed, every row's scores are checked, and so is every K/V value it wrote. A
request fails if either holds NaN or infinity. The check on written values is needed because an
infinite key can get zero weight from its writer's own query, so the writer's scores look fine;
a later query with the opposite sign would turn it into NaN. With both checks, everything stored
is finite, so a failure is the fault of that step for that request. Only that request fails;
everyone else keeps their cache and this step's work. As a safeguard against memory corrupted some
other way, the stored K/V the failed rows read is checked too (summing each block first, in
float32 even for a half-precision cache, so a long sequence takes milliseconds, not seconds): a block holding NaN or infinity is
removed from the cache along with everything cached after it (and the source of a copy-on-write
made from it this step), and every sequence using it computes it again. What the failed rows
wrote is zeroed, because a GPU kernel that reads whole blocks would turn a leftover NaN into NaN
output (zero times NaN is NaN). An exception in a step still empties the whole cache, since then
nobody knows what was written.

## Open questions, answered

| # | Answer |
|---|---|
| Q1 | Lazy copy-on-write. Eager copying pays for children that are pruned before writing. |
| Q2 | 600 s. Any access resets it. Children inherit the parent's TTL. |
| Q3 | Yes, see I4. |
| Q4 | Deferred: one model per server. |
| Q5 | Deferred until Project 2 starts. |

## Not built yet

FlashInfer (T13) and the vLLM/SGLang comparison (T15) need an NVIDIA GPU, which this machine does
not have. Kernel code that has never run should not be presented as finished, so they wait for a
rented GPU. The KV tensor already uses FlashInfer's layout, so the backend can be added without
changing anything else.

## ADR-0002: contract changes

- **Status:** accepted for the build under Tobby's instruction to look for better solutions.
  Tobby's own explanation is still to be written.
- **Date:** 2026-12-20
- **Changes to section 09.** Additions only; no signature was removed.
  - `Sequence.next_position` and `Sequence.is_replay` (B2).
  - `slot_mapping` may contain `-1`, meaning "do not write this token's K/V" (B2).
  - `KVCacheManager.mark_cold(owner)` (I2), `discard(blocks)` (I7) and
    `attach_prefix(seq)` (I1).
  - `Scheduler` takes a `reclaim_idle(shortage)` callback (B7).
- **Changes to section 03 invariants.** 3 and 4 use *sealed* and *cached* (B1, B4), 5 uses
  `num_computed` (B5), and 7 is new (B4).

### Can I explain it?
_(Tobby: fill in.)_
