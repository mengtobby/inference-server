"""Write a small deterministic Qwen checkpoint and tokenizer for local benchmarks."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen2Config, Qwen2ForCausalLM


def make_model(path: Path, seed: int = 0) -> None:
    """Create a complete local checkpoint with 256 valid token IDs."""
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    config = Qwen2Config(
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=256,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        max_position_embeddings=2048,
    )
    model = Qwen2ForCausalLM(config)
    model.save_pretrained(path)
    words = ["[UNK]", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    tokenizer = Tokenizer(
        WordLevel(
            {w: i for i, w in enumerate(words + [f"token{i}" for i in range(252)])},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "generation_config.json").write_text(json.dumps({"eos_token_id": 3}), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make_model(args.directory, args.seed)


if __name__ == "__main__":
    main()
