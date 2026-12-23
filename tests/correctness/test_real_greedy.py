"""The spec's end-to-end check: 256 greedy tokens from the real model, token for token.

The whole engine runs here (scheduler, paged cache, prefix cache, sampler), with two
prompts batched together, and then the first prompt again so it is served from the cache.
"""

from pathlib import Path

import pytest

LENGTH = 256
# A shared opening several blocks long, so the later requests reuse cached blocks.
OPENING = (
    "You are a careful assistant. Answer in plain English, keep every sentence short, and do not "
    "use lists unless the user asks for one. If you are unsure of a fact, say so clearly. "
)
PROMPTS = [
    OPENING + "Write a short story about a lighthouse keeper.",
    OPENING + "List facts about the planet Mars.",
]


def hf_cached_greedy(hf_model, prompt: list[int], count: int) -> list[int]:
    """Greedy decoding with Hugging Face's own KV cache, never stopping at end-of-text."""
    import torch

    generated: list[int] = []
    with torch.inference_mode():
        out = hf_model(input_ids=torch.tensor([prompt]), use_cache=True)
        for _ in range(count):
            token = int(out.logits[0, -1].argmax())
            generated.append(token)
            out = hf_model(
                input_ids=torch.tensor([[token]]),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
    return generated


def run(engine, prompts: list[list[int]]) -> dict[str, list[int]]:
    from forkserve.engine.sequence import SamplingParams
    from forkserve.engine.types import TokenEvent

    ids = [engine.submit(p, SamplingParams(max_tokens=LENGTH)) for p in prompts]
    out: dict[str, list[int]] = {rid: [] for rid in ids}
    while engine.has_work():
        for event in engine.step():
            if isinstance(event, TokenEvent):
                out[event.request_id].append(event.token)
    return {rid: out[rid] for rid in ids}


@pytest.mark.model
# About 1,000 forward passes of the real model on a CPU, Hugging Face's and ours: 280 s on the
# development laptop, too close to the suite's 300 s limit.
@pytest.mark.timeout(900)
def test_256_greedy_tokens_match_hugging_face(model_dir: Path, hf_qwen, tokenizer) -> None:
    from forkserve.engine.factory import build_engine
    from forkserve.engine.types import EngineConfig

    prompts = [tokenizer.encode(text) for text in PROMPTS]
    expected = [hf_cached_greedy(hf_qwen, p, LENGTH) for p in prompts]
    engine = build_engine(model_dir, EngineConfig(num_blocks=256, debug=True))
    together = list(run(engine, prompts).values())
    again = list(run(engine, prompts[:1]).values())
    for got, want in zip(together + again, expected + expected[:1], strict=True):
        first = next((i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b), None)
        assert first is None, f"first differing token at {first}: {got[first]} != {want[first]}"
        assert len(got) == LENGTH
    assert engine.stats().cached_prompt_tokens > 0
