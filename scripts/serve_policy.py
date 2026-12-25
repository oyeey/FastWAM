"""Serve a FastWAM checkpoint over the OpenPI-compatible websocket protocol.

Example:
    python scripts/serve_policy.py \\
      --ckpt runs/insert_chip_into_baseboard/2026-12-24_15-40-19/checkpoints/weights/step_002500.pt \\
      --dataset-stats runs/insert_chip_into_baseboard/2026-12-24_15-40-19/dataset_stats.json \\
      --port 50051

Model and data settings (num_frames, crops, ...) come from the `config.yaml` saved in the run
directory, not from the current `configs/`, so they always match how the checkpoint was trained.
The policy is warmed up before the port opens; clients can connect only once it is ready.
"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.serving.fastwam_policy import FastWAMPolicy  # noqa: E402
from fastwam.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: E402
from fastwam.utils.config_resolvers import register_default_resolvers  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="FastWAM .pt checkpoint path")
    parser.add_argument("--dataset-stats", required=True, help="dataset_stats.json from the same run")
    parser.add_argument(
        "--run-config",
        default=None,
        help="Training config.yaml of the run. Defaults to config.yaml next to --dataset-stats.",
    )
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mixed-precision", default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--sigma-shift", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--compile-action-infer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--default-prompt", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    register_default_resolvers()

    ckpt = Path(args.ckpt).expanduser().resolve()
    stats = Path(args.dataset_stats).expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    if not stats.is_file():
        raise FileNotFoundError(f"dataset stats not found: {stats}")
    run_config = Path(args.run_config).expanduser().resolve() if args.run_config else stats.parent / "config.yaml"
    if not run_config.is_file():
        raise FileNotFoundError(f"run config not found: {run_config}. Pass --run-config explicitly.")

    cfg = OmegaConf.load(run_config)
    num_frames = int(cfg.data.train.num_frames)
    logger.info("Run config: %s", run_config)
    logger.info(
        "num_frames=%d -> action_horizon=%d | tienyi_task=%s | image_crop=%s",
        num_frames,
        num_frames - 1,
        cfg.get("tienyi_task"),
        OmegaConf.to_container(cfg.data.image_crop, resolve=True) if "image_crop" in cfg.data else None,
    )
    policy = FastWAMPolicy(
        cfg,
        checkpoint_path=str(ckpt),
        dataset_stats_path=str(stats),
        device=args.device,
        mixed_precision=args.mixed_precision,
        num_inference_steps=args.num_inference_steps,
        sigma_shift=args.sigma_shift,
        seed=args.seed,
        compile_action_infer=args.compile_action_infer,
        default_prompt=args.default_prompt,
    )
    # Compiling takes minutes and blocks the event loop, so finish it before accepting connections.
    policy.warmup()

    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except socket.gaierror:
        local_ip = "unknown"
    logger.info("Creating server (host: %s, ip: %s, port: %s)", hostname, local_ip, args.port)

    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
