"""A complete tiny model directory: random Qwen2 checkpoint plus a word-level tokenizer."""

import json
from pathlib import Path

from hf_oracle import make_tiny_hf_checkpoint
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

TINY_EOS_ID = 3


def make_tiny_model_dir(path: Path, seed: int) -> Path:
    """Write checkpoint, tokenizer and generation config; words are "hello" and "token0".."""
    make_tiny_hf_checkpoint(path, seed)
    words = ["[UNK]", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "hello"]
    vocab = {word: i for i, word in enumerate(words + [f"token{i}" for i in range(251)])}
    tokenizer = RawTokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "generation_config.json").write_text(json.dumps({"eos_token_id": TINY_EOS_ID}))
    return path
