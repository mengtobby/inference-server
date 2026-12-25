"""The server's command line reaches the engine configuration."""

import pytest

from forkserve.__main__ import engine_config, parse_args


def test_scheduler_flags_reach_the_engine_config() -> None:
    args = parse_args(
        [
            "--max-batch-tokens",
            "4096",
            "--prefill-chunk",
            "128",
            "--prefill-budget-while-decoding",
            "64",
            "--no-prefix-cache",
        ]
    )
    config = engine_config(args)
    assert config.scheduler.max_batch_tokens == 4096
    assert config.scheduler.prefill_chunk == 128
    assert config.scheduler.prefill_budget_while_decoding == 64
    assert not config.enable_prefix_cache


def test_scheduler_defaults_are_kept_without_flags() -> None:
    from forkserve.sched.scheduler import SchedulerConfig

    assert engine_config(parse_args([])).scheduler == SchedulerConfig()


@pytest.mark.parametrize("flag", ["--max-batch-tokens", "--prefill-budget-while-decoding"])
def test_scheduler_flags_must_be_positive(flag: str) -> None:
    with pytest.raises(SystemExit):
        engine_config(parse_args([flag, "0"]))
