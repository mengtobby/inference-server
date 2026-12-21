"""Local Hugging Face reference models for parity tests."""

from collections.abc import Collection, Sequence
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, PreTrainedModel, Qwen2Config, Qwen2ForCausalLM


def make_tiny_hf_checkpoint(tmp_dir: Path, seed: int, **overrides: object) -> Path:
    """Save a deterministic checkpoint with nontrivial biases and norms."""
    torch.manual_seed(seed)
    values = dict(
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        num_hidden_layers=3,
        hidden_size=64,
        intermediate_size=96,
        vocab_size=256,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        max_position_embeddings=256,
    )
    values.update(overrides)
    config = Qwen2Config(**values)
    model = Qwen2ForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.normal_(0, 0.1)
            if "norm.weight" in name:
                parameter.add_(1)
    model.save_pretrained(tmp_dir)
    return tmp_dir


def load_hf_reference(model_dir: Path) -> PreTrainedModel:
    """Load the eager fp32 reference from a local checkpoint."""
    return AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()


def hf_layer_outputs(
    hf_model: PreTrainedModel, input_ids: Tensor, position_ids: Tensor | None = None
) -> tuple[list[Tensor], Tensor]:
    """Capture decoder residual outputs and final logits."""
    outputs: list[Tensor] = []

    def capture(_module: object, _inputs: object, output: Tensor | tuple[Tensor, ...]) -> None:
        outputs.append((output[0] if isinstance(output, tuple) else output).squeeze(0))

    handles = [layer.register_forward_hook(capture) for layer in hf_model.model.layers]
    try:
        with torch.inference_mode():
            logits = hf_model(
                input_ids=input_ids.unsqueeze(0),
                position_ids=None if position_ids is None else position_ids.unsqueeze(0),
                use_cache=False,
            ).logits.squeeze(0)
    finally:
        for handle in handles:
            handle.remove()
    return outputs, logits


def hf_greedy(
    hf_model: PreTrainedModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    stop_ids: Collection[int] = (),
) -> list[int]:
    """Decode with full recomputation at every step."""
    tokens = list(prompt_ids)
    generated: list[int] = []
    device = next(hf_model.parameters()).device
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits = hf_model(
                input_ids=torch.tensor([tokens], device=device), use_cache=False
            ).logits
            token = int(logits[0, -1].argmax())
            generated.append(token)
            tokens.append(token)
            if token in stop_ids:
                break
    return generated


def hf_generate_greedy(
    hf_model: PreTrainedModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    stop_ids: Collection[int] = (),
) -> list[int]:
    """Generate with explicit greedy settings and the reference KV cache."""
    from transformers import GenerationConfig

    if max_new_tokens == 0:
        return []
    stops = list(stop_ids)
    config = GenerationConfig(
        do_sample=False,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        eos_token_id=stops or None,
        pad_token_id=stops[0] if stops else 0,
    )
    device = next(hf_model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], device=device)
    with torch.inference_mode():
        # Explicit mask: otherwise HF infers padding from pad_token_id and hides those tokens.
        output = hf_model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
        )
    return output[0, ids.shape[1] :].tolist()
