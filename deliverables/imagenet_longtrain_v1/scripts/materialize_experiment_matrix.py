#!/usr/bin/env python3
"""Materialize the preregistered ImageNet matrix and locality ablations.

The release keeps one human-readable source of truth:
``configs/mergenet_l2_spatial_r3.yaml``.  This utility changes only the seed
and the routing geometry, then emits deterministic flat YAML.  It deliberately
does not expose optimizer, augmentation, depth, compression, or data-path
overrides, so matched comparisons cannot silently drift.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "mergenet_l2_spatial_r3.yaml"

COMMON_KEYS = {
    "aa", "amp", "attn_drop_rate", "batch_size", "checkpoint_hist",
    "clip_grad", "clip_mode", "color_jitter", "cooldown_epochs", "crop_pct",
    "cutmix", "dataset", "distill_weight", "drop_path_rate", "drop_rate",
    "epochs", "eval_metric", "feat_distill_token_weight", "feat_distill_weight",
    "find_unused_parameters", "img_size", "log_interval", "lr", "min_lr",
    "mixup", "mixup_mode", "mixup_prob", "mixup_switch_prob", "model_ema",
    "model_ema_decay", "no_prefetcher", "num_classes", "opt", "opt_eps",
    "patch_size", "pin_mem", "pretrained", "recount", "recovery_interval",
    "remode", "reprob", "routing_distill_weight", "sched", "seed", "smoothing",
    "train_interpolation", "train_split", "update_freq", "val_split",
    "validation_batch_size", "warmup_epochs", "warmup_lr", "weight_decay",
    "worker_seeding", "workers",
}


def scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("configuration contains a non-finite float")
        rendered = repr(value)
        if "e" in rendered.lower():
            mantissa, exponent = re.split("[eE]", rendered)
            if "." not in mantissa:
                mantissa += ".0"
            rendered = f"{mantissa}e{exponent}"
        return rendered
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"unsupported YAML scalar: {type(value).__name__}")


def config_bytes(config: Mapping[str, Any]) -> bytes:
    lines = []
    for key in sorted(config):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"unsafe key: {key!r}")
        lines.append(f"{key}: {scalar(config[key])}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def load_base() -> dict[str, Any]:
    value = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"base config is not a mapping: {BASE}")
    required = {
        "model": "mergenet_small_cls",
        "patch_size": 8,
        "local_depth": 6,
        "latent_depth": 6,
        "lambda_local": 2.0,
        "dtem_window_size": 0,
        "dtem_spatial_radius": 3.0,
        "dtem_spatial_metric": "euclidean",
        "dtem_spatial_backend": "sparse",
        "pretrained": False,
        "epochs": 300,
        "model_ema": True,
    }
    wrong = {key: (value.get(key), wanted) for key, wanted in required.items() if value.get(key) != wanted}
    if wrong:
        raise ValueError(f"canonical R3 contract drift: {wrong}")
    for key in (
        "distill_weight", "routing_distill_weight", "feat_distill_weight",
        "feat_distill_token_weight",
    ):
        if float(value.get(key, 0.0)) != 0.0:
            raise ValueError(f"no-KD contract drift: {key}")
    return value


def mergenet_variant(base: Mapping[str, Any], *, seed: int, window: int,
                     radius: float | None, backend: str) -> dict[str, Any]:
    value = dict(base)
    value.update(
        seed=int(seed),
        dtem_window_size=int(window),
        dtem_spatial_radius=radius,
        dtem_spatial_metric="euclidean",
        dtem_spatial_backend=backend,
    )
    return value


def dense_variant(base: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
    value = {key: base[key] for key in COMMON_KEYS}
    value["model"] = "deit_small_patch16_224"
    value["seed"] = int(seed)
    return value


def expected_files() -> dict[Path, bytes]:
    base = load_base()
    output: dict[Path, bytes] = {}
    output[ROOT / "configs" / "deit_small_p8_baseline.yaml"] = config_bytes(
        dense_variant(base, seed=42)
    )

    for seed in (42, 43, 44):
        output[ROOT / "configs" / "formal" / f"mn_l2_spatial_r3__seed{seed}.yaml"] = config_bytes(
            mergenet_variant(base, seed=seed, window=0, radius=3.0, backend="sparse")
        )
        output[ROOT / "configs" / "formal" / f"mn_l2_global__seed{seed}.yaml"] = config_bytes(
            mergenet_variant(base, seed=seed, window=0, radius=None, backend="dense")
        )
        output[ROOT / "configs" / "formal" / f"deit_dense__seed{seed}.yaml"] = config_bytes(
            dense_variant(base, seed=seed)
        )
    output[ROOT / "configs" / "formal" / "mn_l2_flat_w8__seed42.yaml"] = config_bytes(
        mergenet_variant(base, seed=42, window=8, radius=None, backend="dense")
    )

    for radius in (1, 2, 3, 4, 6, 8):
        output[ROOT / "configs" / "ablations" / f"mn_l2_spatial_r{radius}.yaml"] = config_bytes(
            mergenet_variant(base, seed=42, window=0, radius=float(radius), backend="sparse")
        )
    output[ROOT / "configs" / "ablations" / "mn_l2_spatial_r3_dense.yaml"] = config_bytes(
        mergenet_variant(base, seed=42, window=0, radius=3.0, backend="dense")
    )
    l4_r3 = mergenet_variant(base, seed=42, window=0, radius=3.0, backend="sparse")
    l4_r3.update(local_depth=4, latent_depth=8, lambda_local=4.0, local_block_window=32)
    output[ROOT / "configs" / "ablations" / "mn_l4_spatial_r3.yaml"] = config_bytes(l4_r3)
    output[ROOT / "configs" / "ablations" / "mn_l2_global.yaml"] = config_bytes(
        mergenet_variant(base, seed=42, window=0, radius=None, backend="dense")
    )
    output[ROOT / "configs" / "ablations" / "mn_l2_flat_w8.yaml"] = config_bytes(
        mergenet_variant(base, seed=42, window=8, radius=None, backend="dense")
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="materialize the matrix")
    mode.add_argument("--check", action="store_true", help="verify committed files")
    args = parser.parse_args()

    expected = expected_files()
    errors: list[str] = []
    for path, content in sorted(expected.items()):
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        elif not path.is_file():
            errors.append(f"missing: {path.relative_to(ROOT)}")
        elif path.read_bytes() != content:
            errors.append(f"drift: {path.relative_to(ROOT)}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    print(f"experiment matrix {'written' if args.write else 'verified'}: {len(expected)} configs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
