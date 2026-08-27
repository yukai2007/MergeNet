#!/usr/bin/env python3
"""CPU-only type and identity gates for the full-state resume verifier."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "scripts" / "verify_resume_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("resume_verifier", VERIFIER)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def expect_failure(fn, needle: str) -> None:
    try:
        fn()
    except RuntimeError as exc:
        assert needle in str(exc), (needle, str(exc))
    else:
        raise AssertionError(f"expected failure containing {needle!r}")


def base_checkpoint():
    return {
        "epoch": 164,
        "state_dict": {"weight": object()},
        "state_dict_ema": {"weight": object()},
        "optimizer": {"param_groups": [1]},
        "amp_scaler": {"scale": 65536.0},
        "args": {
            "model": "mergenet_small_cls",
            "pretrained": False,
            "model_ema": True,
            "seed": 42,
            "experiment": "mn_l2_spatial_r3__seed42",
            "world_size": 8,
            "batch_size": 64,
            "update_freq": 2,
        },
    }


def run_verifier(checkpoint, config_value=None, expected_epoch=None, world_size=8):
    config_value = config_value or {
        "model": "mergenet_small_cls",
        "pretrained": False,
        "model_ema": True,
        "seed": 42,
        "batch_size": 64,
        "update_freq": 1,
    }
    with tempfile.TemporaryDirectory(prefix="resume-verifier-contract-") as tmp:
        tmp_path = Path(tmp)
        checkpoint_path = tmp_path / "last.pth.tar"
        config_path = tmp_path / "config.yaml"
        with zipfile.ZipFile(checkpoint_path, "w") as archive:
            archive.writestr("archive/data.pkl", b"contract")
        config_path.write_text(yaml.safe_dump(config_value), encoding="utf-8")
        argv = [
            str(VERIFIER),
            "--checkpoint", str(checkpoint_path),
            "--config", str(config_path),
            "--seed", "42",
            "--world-size", str(world_size),
            "--global-batch", "1024",
            "--run-name", "mn_l2_spatial_r3__seed42",
        ]
        if expected_epoch is not None:
            argv.extend(("--expected-epoch", str(expected_epoch)))
        fake_torch = SimpleNamespace(load=lambda *args, **kwargs: checkpoint)
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"torch": fake_torch}):
            with redirect_stdout(io.StringIO()):
                return module.main()


def main():
    assert module.equal_value(False, False)
    assert module.equal_value(2.0, 2.0)
    assert not module.equal_value(True, 1)
    assert not module.equal_value(2, 2.0)
    assert not module.equal_value("2.0", 2.0)
    for value in (True, 0, -1, 8.0, "8"):
        expect_failure(
            lambda value=value: module.require_positive_int(value, "probe"),
            "must be a positive integer",
        )

    assert run_verifier(base_checkpoint()) == 0

    bad_epoch = base_checkpoint()
    bad_epoch["epoch"] = 164.9
    expect_failure(lambda: run_verifier(bad_epoch), "epoch must be an integer")

    bad_world = base_checkpoint()
    bad_world["args"]["world_size"] = "8"
    expect_failure(lambda: run_verifier(bad_world), "world_size must be a positive integer")

    bad_batch = base_checkpoint()
    bad_batch["args"]["batch_size"] = 0
    expect_failure(lambda: run_verifier(bad_batch), "batch_size must be a positive integer")

    bad_update = base_checkpoint()
    bad_update["args"]["update_freq"] = 2.0
    expect_failure(lambda: run_verifier(bad_update), "update_freq must be a positive integer")

    bad_type = base_checkpoint()
    bad_type["args"]["model_ema"] = 1
    expect_failure(lambda: run_verifier(bad_type), "scientific config drift")

    missing_none = base_checkpoint()
    config_with_none = {
        "model": "mergenet_small_cls",
        "pretrained": False,
        "model_ema": True,
        "optional_protocol_field": None,
        "seed": 42,
        "batch_size": 64,
        "update_freq": 1,
    }
    expect_failure(
        lambda: run_verifier(missing_none, config_with_none),
        "optional_protocol_field",
    )

    expect_failure(
        lambda: run_verifier(base_checkpoint(), world_size=4),
        "checkpoint world size=8, expected 4",
    )

    bad_global = base_checkpoint()
    bad_global["args"]["batch_size"] = 32
    expect_failure(lambda: run_verifier(bad_global), "global batch=512")

    expect_failure(
        lambda: run_verifier(base_checkpoint(), expected_epoch=299),
        "expected exact epoch=299",
    )

    print("RESUME_VERIFIER_CONTRACT_PASS")


if __name__ == "__main__":
    main()
