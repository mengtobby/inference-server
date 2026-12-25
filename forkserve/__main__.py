"""Run the HTTP server; loopback is the default because it has no authentication."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
import uvicorn

from forkserve.api.server import create_app
from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.types import EngineConfig
from forkserve.model.config import load_config
from forkserve.model.hub import load_stop_ids, resolve_model_dir
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.model.tokenizer import load_tokenizer
from forkserve.sched.scheduler import SchedulerConfig


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line; scheduler flags left out keep their defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--num-blocks", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address; the server has no authentication"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--threads", type=int, help="CPU threads (default: chosen by PyTorch)")
    parser.add_argument("--trace-file", type=Path)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--max-batch-tokens", type=positive, help="Tokens in one step")
    parser.add_argument("--prefill-chunk", type=positive, help="Prompt tokens per sequence a step")
    parser.add_argument(
        "--prefill-budget-while-decoding",
        type=positive,
        help="Prompt tokens in a step that also decodes",
    )
    args = parser.parse_args(argv)
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    return args


def engine_config(args: argparse.Namespace) -> EngineConfig:
    """The engine settings the command line asks for."""
    defaults = SchedulerConfig()
    scheduler = SchedulerConfig(
        max_batch_tokens=args.max_batch_tokens or defaults.max_batch_tokens,
        max_num_seqs=defaults.max_num_seqs,
        prefill_chunk=args.prefill_chunk or defaults.prefill_chunk,
        dedupe_inflight=defaults.dedupe_inflight,
        prefill_budget_while_decoding=(
            args.prefill_budget_while_decoding or defaults.prefill_budget_while_decoding
        ),
    )
    return EngineConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        scheduler=scheduler,
        enable_prefix_cache=not args.no_prefix_cache,
    )


def main() -> None:
    """Load one checkpoint and serve it on the requested address."""
    args = parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    model_dir = args.model_dir if args.model_dir is not None else resolve_model_dir()
    config = load_config(model_dir)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.dtype
    ]
    weights = load_weights(model_dir, config, dtype=dtype)
    model = QwenModel(weights, config, TorchRefBackend())
    engine = Engine(
        model, engine_config(args), stop_ids=() if args.ignore_eos else load_stop_ids(model_dir)
    )
    app = create_app(engine, load_tokenizer(model_dir), model_dir.name, args.trace_file)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
