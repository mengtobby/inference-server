"""Run the HTTP server; loopback is the default because it has no authentication."""

import argparse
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


def main() -> None:
    """Load one checkpoint and serve it on the requested address."""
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
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    model_dir = args.model_dir if args.model_dir is not None else resolve_model_dir()
    config = load_config(model_dir)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.dtype
    ]
    weights = load_weights(model_dir, config, dtype=dtype)
    model = QwenModel(weights, config, TorchRefBackend())
    engine_config = EngineConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        enable_prefix_cache=not args.no_prefix_cache,
    )
    engine = Engine(
        model, engine_config, stop_ids=() if args.ignore_eos else load_stop_ids(model_dir)
    )
    app = create_app(engine, load_tokenizer(model_dir), model_dir.name, args.trace_file)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
