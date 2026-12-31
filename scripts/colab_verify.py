"""Run the Google Colab Gate 5 CUDA verification suite and emit a structured JSON report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import fire

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from colab.check_cuda_checkpoint import check_cuda_checkpoint
from colab.check_cuda_dense import check_cuda_dense
from colab.check_cuda_eval import check_cuda_eval
from colab.check_cuda_infer import check_cuda_infer
from colab.check_cuda_moe import check_cuda_moe


def colab_verify() -> int:
    torch_absent = "torch" not in sys.modules
    cuda_available = bool(fire.cuda.is_available())
    if (not torch_absent) or (not cuda_available):
        err = "torch must not be imported" if not torch_absent else "CUDA device is not available"
        report = {
            "status": "FAIL",
            "torch_absent": torch_absent,
            "cuda_available": cuda_available,
            "error": err,
            "checks": {},
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    checks_spec: tuple[tuple[str, Callable[[str], dict[str, object]]], ...] = (
        ("dense", check_cuda_dense),
        ("moe", check_cuda_moe),
        ("checkpoint", check_cuda_checkpoint),
        ("infer", check_cuda_infer),
        ("eval", check_cuda_eval),
    )
    results: dict[str, dict[str, object]] = {}
    all_ok = True
    for name, fn in checks_spec:
        try:
            res = fn("cuda:0")
            results[name] = res
            if res.get("status") != "PASS":
                all_ok = False
        except Exception as exc:
            results[name] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
            all_ok = False

    torch_absent = "torch" not in sys.modules
    if not torch_absent:
        all_ok = False

    report = {
        "status": "PASS" if all_ok else "FAIL",
        "torch_absent": torch_absent,
        "cuda_available": cuda_available,
        "device_name": str(fire.cuda.get_device_name(0)),
        "bf16_supported": bool(fire.cuda.is_bf16_supported()),
        "checks": results,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(colab_verify())
