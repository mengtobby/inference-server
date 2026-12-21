import pytest
import torch
from hf_oracle import load_hf_reference, make_tiny_hf_checkpoint

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.model.runner import ModelRunner
from forkserve.sched.batch import Batch, ScheduledSeq


class FakeKV:
    num_blocks = 160
    block_size = 1

    def pending_copies(self):
        return []

    def is_writable(self, block_id):
        return True


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("model"), 42)
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend()), load_hf_reference(path)


@pytest.mark.parametrize("length", [15, 16, 17, 31, 33])
@pytest.mark.parametrize("block_size", [1, 16])
@pytest.mark.parametrize("chunk", [1, 7, 16, 64])
def test_logits(models, length, block_size, chunk):
    model, hf = models
    kv = FakeKV()
    kv.block_size = block_size
    runner = ModelRunner(model, kv)
    tokens = torch.randint(
        0, 256, (length,), generator=torch.Generator().manual_seed(length)
    ).tolist()
    table = list(reversed(range((length + block_size - 1) // block_size)))
    seq = Sequence("a", tokens, 0, table, SamplingParams())
    with torch.inference_mode():
        expected = hf(input_ids=torch.tensor([tokens]), use_cache=False).logits[0, -1]
    while seq.num_computed < length:
        count = min(chunk, length - seq.num_computed)
        logits = runner.forward(Batch([ScheduledSeq(seq, count, True)], count))
        seq.num_computed += count
    torch.testing.assert_close(logits[0], expected, atol=1e-3, rtol=0)
    before = runner.kv_cache.clone()
    replay = runner.forward(Batch([ScheduledSeq(seq, 1, False)], 1))
    torch.testing.assert_close(replay[0], expected, atol=1e-3, rtol=0)
    assert torch.equal(before, runner.kv_cache)


def test_greedy_and_batch(models):
    from hf_oracle import hf_greedy

    model, hf = models
    kv = FakeKV()
    runner = ModelRunner(model, kv)
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    seqs = [
        Sequence(str(i), prompt.copy(), 0, list(range(i * 80, i * 80 + 80)), SamplingParams())
        for i, prompt in enumerate(prompts)
    ]
    items = [ScheduledSeq(seq, len(seq.tokens), True) for seq in seqs]
    logits = runner.forward(Batch(items, sum(len(seq.tokens) for seq in seqs)))
    for i, seq in enumerate(seqs):
        with torch.inference_mode():
            expected = hf(input_ids=torch.tensor([seq.tokens]), use_cache=False).logits[0, -1]
        torch.testing.assert_close(logits[i], expected, atol=1e-3, rtol=0)
    seq = seqs[0]
    seq.num_computed = len(seq.tokens)
    generated = []
    for _ in range(64):
        token = int(logits[0].argmax())
        generated.append(token)
        seq.tokens.append(token)
        logits = runner.forward(Batch([ScheduledSeq(seq, 1, False)], 1))
        seq.num_computed += 1
    assert generated == hf_greedy(hf, prompts[0], 64)


def test_mixed_batch_matches_alone(models):
    model, _ = models
    kv = FakeKV()
    kv.block_size = 16
    runner = ModelRunner(model, kv)
    prompts = [[9, 8, 7, 6], [12, 13, 14], [21, 22, 23, 24, 25]]
    seqs = [
        Sequence(str(i), p.copy(), 0, [10 + i * 3], SamplingParams()) for i, p in enumerate(prompts)
    ]
    for seq in seqs[1:]:
        runner.forward(Batch([ScheduledSeq(seq, len(seq.tokens), True)], len(seq.tokens)))
        seq.num_computed = len(seq.tokens)
    seqs[1].tokens.append(15)
    items = [
        ScheduledSeq(seqs[0], 4, True),
        ScheduledSeq(seqs[1], 1, False),
        ScheduledSeq(seqs[2], 1, False),
    ]
    before = runner.kv_cache[:, seqs[2].block_table].clone()
    actual = runner.forward(Batch(items, 6))
    assert torch.equal(before, runner.kv_cache[:, seqs[2].block_table])
    for index, seq in enumerate(seqs):
        alone = ModelRunner(model, kv)
        other = Sequence("alone", seq.tokens.copy(), 0, [2], SamplingParams())
        expected = alone.forward(
            Batch([ScheduledSeq(other, len(other.tokens), True)], len(other.tokens))
        )
        torch.testing.assert_close(actual[index], expected[0], atol=1e-5, rtol=0)


@pytest.mark.model
@pytest.mark.parametrize("prompt", ["Hello, how are you?", "Explain the moon briefly."])
def test_real_checkpoint(qwen_config, qwen_weights, hf_qwen, tokenizer, prompt):
    from hf_oracle import hf_greedy

    torch.set_num_threads(1)
    tokens = tokenizer.encode(prompt)
    kv = FakeKV()
    kv.block_size = 16
    model = QwenModel(qwen_weights, qwen_config, TorchRefBackend())
    runner = ModelRunner(model, kv)
    table = list(reversed(range((len(tokens) + 16 + 15) // 16)))
    seq = Sequence("real", tokens.copy(), 0, table, SamplingParams())
    logits = runner.forward(Batch([ScheduledSeq(seq, len(tokens), True)], len(tokens)))
    with torch.inference_mode():
        expected = hf_qwen(input_ids=torch.tensor([tokens]), use_cache=False).logits[0, -1]
    torch.testing.assert_close(logits[0], expected.float(), atol=1e-3, rtol=0)
    seq.num_computed = len(tokens)
    generated = []
    for _ in range(16):
        token = int(logits[0].argmax())
        generated.append(token)
        seq.tokens.append(token)
        logits = runner.forward(Batch([ScheduledSeq(seq, 1, False)], 1))
        seq.num_computed += 1
    assert generated == hf_greedy(hf_qwen, tokens, 16)


@pytest.mark.parametrize("length", [15, 16, 17, 31, 33])
@pytest.mark.parametrize("block_size", [1, 16])
def test_decode_logits_at_each_step(models, length, block_size):
    model, hf = models
    kv = FakeKV()
    kv.block_size = block_size
    runner = ModelRunner(model, kv)
    tokens = torch.randint(0, 256, (length,), generator=torch.Generator().manual_seed(100 + length))
    seq = Sequence(
        "decode",
        tokens.tolist(),
        0,
        list(reversed(range((length + block_size - 1) // block_size))),
        SamplingParams(),
    )
    with torch.inference_mode():
        expected = hf(input_ids=tokens.unsqueeze(0), use_cache=False).logits[0]
    for pos in range(length):
        logits = runner.forward(Batch([ScheduledSeq(seq, 1, pos == 0)], 1))
        torch.testing.assert_close(logits[0], expected[pos], atol=1e-3, rtol=0)
        seq.num_computed += 1
