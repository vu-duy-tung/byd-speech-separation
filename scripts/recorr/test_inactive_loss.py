#!/usr/bin/env python3
"""Inactive-slot PIT: loud extra streams must be penalized; silent ones not."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sr_corrnet.models.SR_CorrNet_SS.loss import PIT_SISNR_time, _inactive_target_mask


def main() -> None:
    torch.manual_seed(0)
    t = 8000
    speech = torch.randn(1, t)
    silent = torch.zeros(1, t)
    loud = 0.3 * torch.randn(1, t)
    quiet = 1.0e-5 * torch.randn(1, t)

    mask = _inactive_target_mask([speech, silent])
    assert bool(mask[0, 0].item()) is False
    assert bool(mask[1, 0].item()) is True

    crit = PIT_SISNR_time(scale_inv=True, device=torch.device("cpu"))
    loss_loud = float(crit([speech, loud], [speech, silent]).item())
    loss_quiet = float(crit([speech, quiet], [speech, silent]).item())
    if not (loss_loud > loss_quiet + 5.0):
        raise SystemExit(
            f"expected loud extra stream to be worse: loud={loss_loud:.2f} quiet={loss_quiet:.2f}"
        )

    _, perm = crit(
        [quiet, speech], [speech, silent], return_perm_idx=True
    )
    # estimate0=quiet should match silent target (index 1); estimate1=speech → target 0
    if list(perm) != [1, 0]:
        raise SystemExit(f"unexpected PIT assignment {perm}")
    print(f"ok  loud={loss_loud:.2f}  quiet={loss_quiet:.2f}  perm={perm}")


if __name__ == "__main__":
    main()
