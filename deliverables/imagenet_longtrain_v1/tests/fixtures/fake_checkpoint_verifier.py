#!/usr/bin/env python3
"""Cheap launcher-contract double for final checkpoint verification."""

from __future__ import annotations

import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--world-size", type=int, required=True)
parser.add_argument("--global-batch", type=int, required=True)
parser.add_argument("--run-name", required=True)
parser.add_argument("--expected-epoch", type=int, required=True)
args = parser.parse_args()

if not args.checkpoint.is_file() or not args.config.is_file():
    raise SystemExit("fake verifier requires existing checkpoint and config")
if args.expected_epoch != 299:
    raise SystemExit(f"unexpected final epoch contract: {args.expected_epoch}")
if args.world_size != 8:
    raise SystemExit(f"unexpected final world-size contract: {args.world_size}")
print(f"FAKE_CHECKPOINT_VERIFY_PASS expected_epoch={args.expected_epoch}")
