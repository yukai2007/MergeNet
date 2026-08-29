#!/usr/bin/env python3
"""Fail closed unless a checkpoint is a complete, protocol-compatible resume."""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def fail(message: str) -> None:
    raise RuntimeError(message)


def equal_value(actual: Any, expected: Any) -> bool:
    # Preserve YAML/JSON scalar identity. In particular, Python considers
    # True == 1 and float("0.5") == "0.5" after coercion; neither is an
    # acceptable scientific-config match.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)
    return actual == expected


def require_positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        fail(f"{label} must be a positive integer, got {value!r}")
    return value


def as_mapping(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return vars(value)
    fail(f"{label} is not a mapping")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--global-batch", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--expected-epoch",
        type=int,
        help="also require this exact saved epoch (used by final completion checks)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = args.checkpoint
    if not path.is_file():
        fail(f"resume checkpoint is missing: {path}")
    # A truncated torch.save can still exist as a regular file. Check the zip
    # central directory and every member CRC before allocating tensors.
    if not zipfile.is_zipfile(path):
        fail(f"resume checkpoint is not a PyTorch zip archive: {path}")
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
    if bad_member is not None:
        fail(f"resume checkpoint zip CRC failed at {bad_member}: {path}")

    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        fail("resume checkpoint root is not a mapping")

    for key in ("state_dict", "state_dict_ema", "optimizer", "amp_scaler"):
        value = checkpoint.get(key)
        if not isinstance(value, Mapping) or not value:
            fail(f"resume checkpoint has no non-empty {key}")
    epoch_value = checkpoint.get("epoch")
    if type(epoch_value) is not int:
        fail(f"resume checkpoint epoch must be an integer, got {epoch_value!r}")
    epoch = epoch_value
    if epoch < 0 or epoch >= 300:
        fail(f"resume checkpoint epoch is outside [0, 299]: {epoch}")
    if args.expected_epoch is not None:
        if not 0 <= args.expected_epoch < 300:
            fail(f"requested expected epoch is outside [0, 299]: {args.expected_epoch}")
        if epoch != args.expected_epoch:
            fail(
                f"resume checkpoint epoch={epoch}, "
                f"expected exact epoch={args.expected_epoch}"
            )

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, Mapping):
        fail("config is not a mapping")
    saved_args = as_mapping(checkpoint.get("args"), "checkpoint args")

    topology_owned = {"batch_size", "validation_batch_size", "update_freq", "seed"}
    drift = {}
    for key, expected in config.items():
        if key in topology_owned:
            continue
        if key not in saved_args:
            drift[key] = ("<missing>", expected)
            continue
        actual = saved_args.get(key)
        if not equal_value(actual, expected):
            drift[key] = (actual, expected)
    if drift:
        fail(f"resume checkpoint scientific config drift: {drift}")
    saved_seed = saved_args.get("seed")
    if type(saved_seed) is not int or saved_seed != args.seed:
        fail(f"resume seed={saved_args.get('seed')!r}, expected {args.seed}")
    if saved_args.get("experiment") != args.run_name:
        fail(
            f"resume experiment={saved_args.get('experiment')!r}, "
            f"expected {args.run_name!r}"
        )

    saved_world = require_positive_int(saved_args.get("world_size"), "checkpoint args.world_size")
    saved_batch = require_positive_int(saved_args.get("batch_size"), "checkpoint args.batch_size")
    saved_update = require_positive_int(saved_args.get("update_freq"), "checkpoint args.update_freq")
    requested_world = require_positive_int(args.world_size, "requested world size")
    requested_global = require_positive_int(args.global_batch, "requested global batch")
    if saved_world != requested_world:
        fail(
            f"resume checkpoint world size={saved_world}, "
            f"expected {requested_world}; changing world size would change sampler/RNG identity"
        )
    saved_global = saved_batch * saved_update * saved_world
    if saved_global != requested_global:
        fail(
            f"resume checkpoint global batch={saved_global}, "
            f"expected {requested_global}"
        )

    result = {
        "verified": True,
        "checkpoint": str(path),
        "epoch": epoch,
        "next_epoch": epoch + 1,
        "seed": args.seed,
        "world_size": args.world_size,
        "global_batch": args.global_batch,
        "has_model": True,
        "has_ema": True,
        "has_optimizer": True,
        "has_amp_scaler": True,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"RESUME_CHECKPOINT_VERIFY_FAIL: {exc}", file=__import__("sys").stderr)
        raise SystemExit(2)
