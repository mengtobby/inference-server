import pytest
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as BytePreTokenizer

from forkserve.api.detokenize import IncrementalDetokenizer
from forkserve.model.tokenizer import Tokenizer


def byte_tokenizer():
    alphabet = BytePreTokenizer.alphabet()
    raw = RawTokenizer(BPE({char: i for i, char in enumerate(alphabet)}, []))
    raw.pre_tokenizer = BytePreTokenizer(add_prefix_space=False)
    raw.decoder = ByteLevel()
    return Tokenizer(raw)


def test_utf8_stop_and_finish():
    tokenizer = byte_tokenizer()
    text = "a\U0001f600bc STOP trailing"
    tokens = tokenizer.encode(text)
    decoder = IncrementalDetokenizer(tokenizer, ["STOP", "bc S"])
    parts = [decoder.push(token) for token in tokens]
    assert "".join(parts) + decoder.finish() == "a\U0001f600"
    assert decoder.stopped
    assert decoder.push(tokens[0]) == ""
    decoder = IncrementalDetokenizer(tokenizer)
    assert "".join(decoder.push(t) for t in tokens) + decoder.finish() == text
    assert decoder.finish() == ""


def test_unfinished_character_and_partial_stop():
    tokenizer = byte_tokenizer()
    ids = tokenizer.encode("\U0001f600")
    decoder = IncrementalDetokenizer(tokenizer, ["long stop"])
    assert decoder.push(ids[0]) == ""
    assert decoder.finish() == "\ufffd"
    decoder = IncrementalDetokenizer(tokenizer, ["stop"])
    assert "".join(decoder.push(t) for t in tokenizer.encode("a sto")) == "a "
    assert decoder.finish() == "sto"


def test_window_is_bounded_for_long_output():
    tokenizer = byte_tokenizer()
    decoder = IncrementalDetokenizer(tokenizer, ["xyz"])
    tokens = tokenizer.encode("\U0001f600" + "hello " * 300)
    output = []
    for token in tokens:
        output.append(decoder.push(token))
        assert len(decoder._tokens) < 10
    assert "".join(output) + decoder.finish() == tokenizer.decode(tokens)


def test_replacement_character_stop_waits_for_byte_completion():
    tokenizer = byte_tokenizer()
    decoder = IncrementalDetokenizer(tokenizer, ["\ufffd"])
    ids = tokenizer.encode("\U0001f600")
    assert "".join(decoder.push(token) for token in ids) + decoder.finish() == "\U0001f600"
    decoder = IncrementalDetokenizer(tokenizer, ["\ufffd"])
    assert decoder.push(ids[0]) == ""
    assert decoder.finish() == ""
    assert decoder.stopped


@pytest.mark.parametrize("stop", ["\u7d42\u308f\u308a", "ok\U0001f600"])
def test_stop_prefix_before_split_utf8_character(stop):
    tokenizer = byte_tokenizer()
    decoder = IncrementalDetokenizer(tokenizer, [stop])
    tokens = tokenizer.encode("before " + stop + " after")
    output = [decoder.push(token) for token in tokens]
    assert "".join(output) + decoder.finish() == "before "
    assert decoder.stopped
    assert decoder.push(tokens[0]) == ""
