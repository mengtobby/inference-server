"""Tokenization and Qwen ChatML prompt formatting."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer as RawTokenizer


@dataclass(frozen=True)
class Tokenizer:
    """Wrap a tokenizer without implicit added tokens."""

    tokenizer: RawTokenizer

    def encode(self, text: str) -> list[int]:
        """Encode text, preserving explicit special tokens."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode IDs including special tokens."""
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def load_tokenizer(model_dir: str | os.PathLike[str]) -> Tokenizer:
    """Load the tokenizer serialized with the checkpoint."""
    return Tokenizer(RawTokenizer.from_file(str(Path(model_dir) / "tokenizer.json")))


DEFAULT_SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def format_chat(messages: Sequence[tuple[str, str]]) -> str:
    """Serialize messages in ChatML and open the assistant's next turn.

    Matches Qwen2.5's chat template: when the conversation has no leading system
    message, the template's default system prompt is inserted first.
    """
    if not messages:
        raise ValueError("messages must not be empty")
    if any(role not in {"system", "user", "assistant"} for role, _ in messages):
        raise ValueError("roles must be system, user, or assistant")
    if messages[0][0] != "system":
        messages = [("system", DEFAULT_SYSTEM_PROMPT), *messages]
    return (
        "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in messages)
        + "<|im_start|>assistant\n"
    )
