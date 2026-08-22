import os
import sys
import subprocess
import torch
from loguru import logger
from .dataset import get_dataloaders, get_multi_dataloaders
from .model import Model
from .engine import Engine
from sr_corrnet.utils import util_system, util_dist
from sr_corrnet.utils.decorators import logger_wraps


log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log/system_log.log")


def _parse_gpuid(gpuid_arg):
    return tuple(map(int, str(gpuid_arg).split(',')))


def _launch_torchrun(args, gpuid):
    """Re-exec via torchrun so each rank is a clean process."""
    port = os.environ.get("MASTER_PORT") or str(util_dist.find_free_port())
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpuid)
    env["MASTER_PORT"] = str(port)
    env.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    argv = [a for a in sys.argv[1:]]
    remapped = ",".join(str(i) for i in range(len(gpuid)))
    if "--gpuid" in argv:
        i = argv.index("--gpuid")
        argv[i + 1] = remapped
    else:
        argv.extend(["--gpuid", remapped])

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={len(gpuid)}",
        "--master_port", str(port),
        os.path.abspath(sys.argv[0]),
        *argv,
    ]
    logger.info(f"Launching DDP via torchrun on physical GPUs {gpuid} (visible as {remapped})")
    logger.info(" ".join(cmd))
    result = subprocess.run(cmd, env=env)
    raise SystemExit(result.returncode)


def _main_worker(args, gpuid, local_rank, world_size):
    gpu_id = gpuid[local_rank] if world_size > 1 else gpuid[0]
    device = util_dist.init_distributed(local_rank, world_size, gpu_id)
    logger.remove()
    if util_dist.is_main_process():
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        logger.add(log_file_path, level="DEBUG", mode="w")
        logger.add(sys.stderr, level="INFO")
    else:
        logger.add(sys.stderr, level="WARNING")

    config_name = getattr(args, 'config', 'baseline.yaml')
    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", config_name)
    yaml_dict = util_system.parse_yaml(yaml_path)
    if util_dist.is_main_process():
        logger.info(f"Using config file: {config_name}")
        logger.info(f"GPUs={gpuid} local_rank={local_rank}/{world_size} device={device}")

    config = yaml_dict["config"]
    partitions = config["partitions"][args.engine_mode]
    if util_dist.is_main_process():
        logger.info(f"mode partition : {partitions}")

    if config["is_var_spks"]:
        dataloaders = get_multi_dataloaders(partitions, config)
    else:
        dataloaders = get_dataloaders(partitions, config)

    model = Model(**config["model"])

    engine = Engine(
        args, config, model, dataloaders, gpuid, device,
        local_rank=local_rank, world_size=world_size, gpu_id=gpu_id,
    )
    try:
        if args.engine_mode == "train":
            engine.run()
        else:
            engine.run_eval()
    except Exception:
        import traceback
        err_dir = os.path.dirname(log_file_path)
        os.makedirs(err_dir, exist_ok=True)
        err_path = os.path.join(err_dir, f"rank{local_rank}_error.log")
        with open(err_path, "w") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
        raise
    finally:
        util_dist.cleanup_distributed()


@logger_wraps()
def main(args):
    gpuid = _parse_gpuid(args.gpuid)

    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if len(gpuid) != world_size:
            gpuid = tuple(range(world_size))
        _main_worker(args, gpuid, local_rank=local_rank, world_size=world_size)
        return

    if len(gpuid) == 1:
        _main_worker(args, gpuid, local_rank=0, world_size=1)
        return

    _launch_torchrun(args, gpuid)
