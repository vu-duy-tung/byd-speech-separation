"""Distributed training helpers for SR-CorrNet."""
from __future__ import annotations

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def is_dist_available_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_available_and_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_available_and_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed(local_rank: int, world_size: int, gpu_id: int) -> torch.device:
    """Initialize NCCL process group and bind this process to ``gpu_id``."""
    if world_size <= 1:
        torch.cuda.set_device(gpu_id)
        return torch.device(f"cuda:{gpu_id}")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        raise RuntimeError("MASTER_PORT must be set before init_distributed for world_size > 1")

    torch.cuda.set_device(gpu_id)
    init_kwargs = dict(
        backend="nccl",
        init_method="env://",
        rank=local_rank,
        world_size=world_size,
        # Default 10 min is too short for rank-0-only phases (mid-epoch
        # validation, checkpoint export) that keep other ranks at a barrier.
        timeout=timedelta(hours=2),
    )
    # device_id is available in newer PyTorch; ignore if unsupported
    try:
        dist.init_process_group(
            **init_kwargs, device_id=torch.device(f"cuda:{gpu_id}")
        )
    except TypeError:
        dist.init_process_group(**init_kwargs)
    return torch.device(f"cuda:{gpu_id}")


def cleanup_distributed() -> None:
    """Tear down the process group without a barrier.

    A barrier here is dangerous: if one rank already crashed (or Ctrl+C killed
    the TCPStore server), the remaining ranks hang in HeartbeatMonitor and spam
    "Broken pipe / should dump flag" forever. Destroy best-effort instead.
    """
    if not is_dist_available_and_initialized():
        return
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def wrap_ddp(
    model: torch.nn.Module,
    device: torch.device,
    gpu_id: int,
    find_unused_parameters: bool = False,
) -> torch.nn.Module:
    if get_world_size() <= 1:
        return model
    return DDP(
        model,
        device_ids=[gpu_id],
        output_device=gpu_id,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=False,
    )


def barrier() -> None:
    if is_dist_available_and_initialized():
        dist.barrier()


def all_reduce_min_int(value: int, device: torch.device) -> int:
    """Return MIN(value) across ranks (all must agree for sync triggers)."""
    t = torch.tensor([value], device=device, dtype=torch.int32)
    if is_dist_available_and_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def all_finite_loss(loss: torch.Tensor, device: torch.device) -> bool:
    """True only if loss is finite on every rank."""
    t = torch.tensor([int(torch.isfinite(loss).item())], device=device, dtype=torch.int32)
    if is_dist_available_and_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return t.item() == 1


def all_reduce_sum_floats(values, device: torch.device):
    """SUM a list of floats across ranks; returns a plain list."""
    t = torch.tensor(values, device=device, dtype=torch.float64)
    if is_dist_available_and_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()
