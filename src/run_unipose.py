"""CLI runner for UniPose text-to-pose and pose-edit inside the container."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

from unipose_engine import AVAILABLE_MODELS, DEFAULT_MODEL, UniPoseEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_unipose",
        description="Generate or edit 1-frame 3D SMPL-H poses (.npz) with UniPose.",
    )
    parser.add_argument("prompt", type=str, help="English text prompt describing or editing the pose.")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("UNIPOSE_MODEL", DEFAULT_MODEL),
        help=f"Model identifier ({', '.join(AVAILABLE_MODELS)}). Default: {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--start-pose",
        type=str,
        default=None,
        help="Optional input .npz pose path to enable mode='pose_edit' (22- or 52-joint canonical .npz).",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Frame index to read from --start-pose (default: 0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature over 80 pose-token logits (0.0 = deterministic greedy).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p when temperature > 0 (default: 0.9).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling filter when temperature > 0 (0 = disabled).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of pose samples to generate (default: 1).",
    )
    parser.add_argument(
        "--no-ground-feet",
        action="store_true",
        help="Keep pelvis at rest height instead of grounding lowest foot to y = 0.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .npz path or stem (default: /data/outputs/pose_<timestamp>.npz).",
    )
    return parser


def _load_start_pose_rot_mats(path_str: str, frame: int) -> np.ndarray:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Start pose file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "local_rot_mats" not in data:
            raise ValueError(f"{path} does not contain 'local_rot_mats'.")
        arr = np.asarray(data["local_rot_mats"], dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        return np.ascontiguousarray(arr[frame][None, ...], dtype=np.float32)


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_dir = Path(os.environ.get("UNIPOSE_OUTPUT_DIR", "/data/outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = output_dir / out_path
        out_stem = out_path.with_suffix("") if out_path.suffix == ".npz" else out_path
    else:
        out_stem = output_dir / f"pose_{int(time.time())}"
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    mode = "pose_edit" if args.start_pose else "text_to_pose"
    start_rot_mats = _load_start_pose_rot_mats(args.start_pose, args.frame) if args.start_pose else None

    t0 = time.perf_counter()
    engine = UniPoseEngine(model_name=args.model)
    engine.load()
    print(
        f"[uni-pose-cli] Loaded {engine.model_id} on {engine.device} "
        f"(int8_llm={engine.int8_llm}, skeleton={engine.skeleton.skeleton_name}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    t1 = time.perf_counter()
    prompts = [args.prompt] * max(1, int(args.num_samples))
    samples = engine.generate(
        prompts=prompts,
        mode=mode,
        start_pose_local_rot_mats=start_rot_mats,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        ground_feet=not args.no_ground_feet,
    )
    elapsed_ms = (time.perf_counter() - t1) * 1000.0

    for idx, sample in enumerate(samples):
        target = (
            out_stem.with_suffix(".npz")
            if len(samples) == 1
            else out_stem.parent / f"{out_stem.name}_{idx:02d}.npz"
        )
        np.savez(
            target,
            posed_joints=sample["posed_joints"],
            root_positions=sample["root_positions"],
            local_rot_mats=sample["local_rot_mats"],
            global_rot_mats=sample["global_rot_mats"],
        )
        print(
            f"[uni-pose-cli] Saved {target} "
            f"(mode={mode}, frames={sample['posed_joints'].shape[0]}, joints={sample['posed_joints'].shape[1]})",
            flush=True,
        )

    print(f"[uni-pose-cli] Done in {elapsed_ms:.1f} ms.", flush=True)


if __name__ == "__main__":
    main()
