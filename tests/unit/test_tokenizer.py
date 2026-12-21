import pytest
from prompts import ALL_PROMPTS, CHAT, CHAT_MESSAGES, USER_ONLY_MESSAGES
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer

from forkserve.model.tokenizer import DEFAULT_SYSTEM_PROMPT, format_chat, load_tokenizer


def test_tokenizer(tmp_path):
    raw = RawTokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    raw.add_special_tokens(["<special>"])
    raw.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load_tokenizer(tmp_path)
    ids = tokenizer.encode("hello <special> world")
    assert ids == [1, 3, 2]
    assert tokenizer.decode(ids) == "hello <special> world"


def test_chat():
    assert format_chat([("system", "S"), ("user", "Hi")]) == (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    )
    assert format_chat([("user", "Hi"), ("assistant", "Hello")]) == (
        f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>assistant\n"
    )
    with pytest.raises(ValueError):
        format_chat([])
    with pytest.raises(ValueError):
        format_chat([("tool", "Hi")])


@pytest.mark.model
@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_reference_tokenization(model_dir, tokenizer, name):
    hf = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ids = tokenizer.encode(ALL_PROMPTS[name])
    assert ids == hf.encode(ALL_PROMPTS[name], add_special_tokens=False)
    if name == "single":
        assert len(ids) == 1
    if name == "long":
        assert 400 <= len(ids) <= 700
    if name == "chat":
        messages = [{"role": role, "content": content} for role, content in CHAT_MESSAGES]
        assert hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) == CHAT


@pytest.mark.model
def test_reference_chat_template_without_system(model_dir):
    hf = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    messages = [{"role": role, "content": content} for role, content in USER_ONLY_MESSAGES]
    expected = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert format_chat(USER_ONLY_MESSAGES) == expected
