#!/usr/bin/env python3
"""Run RecorrNet-v2 smoke and check loss/weight/ckpt/eval progress."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/data/mino/BYD/SR_CorrNet_SS")
CFG = "1ch_aishell1mix_var_2_5spk_recorr_v2_smoke.yaml"
LOG_DIR = ROOT / "sr_corrnet/models/SR_CorrNet_SS/log/log_1ch_aishell1mix_var_2_5spk_recorr_v2_smoke"
SCRATCH = LOG_DIR / "scratch_weights"
EXPORT = ROOT / "sr_corrnet/checkpoints/SS/1ch_aishell1mix_var_2_5spk_recorr_v2_smoke/model.pt"


def main():
    os.chdir(ROOT)
    check_only = "--check-only" in sys.argv
    if not check_only:
        if SCRATCH.exists():
            for p in SCRATCH.glob("*"):
                p.unlink()
        env = os.environ.copy()
        env["WANDB_MODE"] = "offline"
        env["CUDA_VISIBLE_DEVICES"] = env.get("SMOKE_GPU", "5")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
        cmd = [
            str(ROOT / ".venv/bin/python"),
            "run.py",
            "--model", "SR_CorrNet_SS",
            "--engine_mode", "train",
            "--config", CFG,
            "--gpuid", "0",
        ]
        print(" ".join(cmd), flush=True)
        proc = subprocess.run(cmd, env=env, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"FAIL: train exited {proc.returncode}")
            return 1

    log = (ROOT / "sr_corrnet/models/SR_CorrNet_SS/log/system_log.log").read_text(errors="replace")
    marker = "Using config file: 1ch_aishell1mix_var_2_5spk_recorr_v2_smoke.yaml"
    idx = log.rfind(marker)
    if idx >= 0:
        log = log[idx:]
    fails = []

    n_step_ckpt = len(re.findall(r"saved step ckpt epoch=\d+ step=", log))
    n_mid = len(re.findall(r"\[mid-eval\]", log))
    n_epoch_valid = len(re.findall(r"\] VALID \(", log))
    n_best = len(re.findall(r"New best model", log))
    finite = re.findall(r"epoch (\d+) train finite=(\d+)/(\d+) dummy=(\d+)", log)
    train_lse = re.findall(r"\[Epoch (\d+)\] TRAIN .*L_se=([-\d.e+]+)", log)
    weights = re.findall(
        r"\[recorr-weights\] epoch=(\d+) step=(\d+) "
        r"rxs_head_final\.fc2\.weight=([\d.e+-]+).*?"
        r"recorr_whead\.fc2\.weight=([\d.e+-]+)",
        log,
    )

    print(
        f"step_ckpt={n_step_ckpt} mid_eval={n_mid} epoch_valid={n_epoch_valid} "
        f"best_updates={n_best} weight_logs={len(weights)} train_rows={train_lse}"
    )
    if n_step_ckpt < 2:
        fails.append(f"expected >=2 step ckpts, got {n_step_ckpt}")
    if n_mid < 2:
        fails.append(f"expected >=2 mid-evals, got {n_mid}")
    if n_epoch_valid < 2:
        fails.append(f"expected >=2 epoch-end valids, got {n_epoch_valid}")
    if n_best < 1:
        fails.append("best_model was never updated")
    if not finite or any(int(d) != 0 or int(a) != int(b) for _, a, b, d in finite):
        fails.append(f"non-clean finite/dummy counts: {finite}")

    if len(train_lse) >= 2:
        e1, e2 = float(train_lse[0][1]), float(train_lse[-1][1])
        print(f"train L_se epoch {train_lse[0][0]}={e1:.3f} -> epoch {train_lse[-1][0]}={e2:.3f}")
    mid_lse = [float(x) for x in re.findall(r"\[mid-eval\].* L_se=([-\d.e+]+)", log)]
    if len(mid_lse) >= 2:
        print(f"mid-eval L_se {mid_lse[0]:.3f} -> {mid_lse[-1]:.3f}  all={['%.2f' % x for x in mid_lse]}")
    else:
        fails.append("could not parse mid-eval L_se")

    if len(weights) >= 2:
        f0, g0 = map(float, weights[0][2:])
        f1, g1 = map(float, weights[-1][2:])
        print(
            f"recorr norms step {weights[0][1]}: rxs_head={f0:.3e} whead={g0:.3e} -> "
            f"step {weights[-1][1]}: rxs_head={f1:.3e} whead={g1:.3e}"
        )
        if abs(f1 - f0) < 1e-8 and abs(g1 - g0) < 1e-8:
            fails.append("Recorr v2 weights did not change")
    else:
        fails.append(f"expected >=2 recorr-weights logs, got {len(weights)}")

    for p in (SCRATCH / "latest.pth", SCRATCH / "best_model.pth", SCRATCH / "best_tracker.json"):
        if not p.exists():
            fails.append(f"missing {p}")
    if not EXPORT.exists():
        fails.append(f"missing export {EXPORT}")
    tracker = {}
    tp = SCRATCH / "best_tracker.json"
    if tp.exists():
        tracker = json.loads(tp.read_text())
        print(f"best_tracker={tracker}")
        if tracker.get("best_metric") is None:
            fails.append("best_tracker has no metric")

    if fails:
        print("FAIL:\n  - " + "\n  - ".join(fails))
        return 1
    print("PASS: RecorrNet-v2 progress smoke (losses, weights, mid-step + epoch-end eval/best ckpt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
