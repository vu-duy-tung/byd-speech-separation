import json
import os
import re
from pathlib import Path

import torch
import numpy as np
from loguru import logger

from sr_corrnet.utils.migrate_checkpoint import migrate_state_dict



_EPOCH_PATTERN = re.compile(r'^epoch\.(\d+)\.(pt|pth|pkl)$')


# ── Best model tracking ─────────────────────────────────────────────────────

class BestModelTracker:
    """Track the best validation metric across epochs.

    Persisted as a lightweight JSON file alongside checkpoints so that
    training resume can restore the best-so-far state.

    Args:
        mode: 'min' for losses (lower is better), 'max' for metrics like SISNRi.
        initial_best: Starting threshold. If None, the first update always wins.
    """

    def __init__(self, mode: str = "min", initial_best: float = None):
        assert mode in ("min", "max"), f"mode must be 'min' or 'max', got '{mode}'"
        self.mode = mode
        self.best_metric = initial_best
        self.best_epoch = -1
        self.best_step = 0

    def update(self, epoch: int, metric: float, step_in_epoch: int = 0) -> bool:
        """Return True if *metric* is a new best."""
        if self.best_metric is None:
            is_best = True
        elif self.mode == "min":
            is_best = metric < self.best_metric
        else:
            is_best = metric > self.best_metric

        if is_best:
            self.best_metric = metric
            self.best_epoch = epoch
            self.best_step = int(step_in_epoch)
        return is_best

    # -- serialisation --------------------------------------------------------

    _FILENAME = "best_tracker.json"

    def state_dict(self) -> dict:
        return {
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "best_step": self.best_step,
            "mode": self.mode,
        }

    def load_state_dict(self, state: dict) -> None:
        self.best_metric = state["best_metric"]
        self.best_epoch = state["best_epoch"]
        self.best_step = int(state.get("best_step", 0) or 0)
        self.mode = state.get("mode", self.mode)

    def save(self, directory: str) -> None:
        path = os.path.join(directory, self._FILENAME)
        with open(path, "w") as f:
            json.dump(self.state_dict(), f)

    def restore(self, directory: str) -> bool:
        """Restore from *directory*. Returns True on success, False if missing."""
        path = os.path.join(directory, self._FILENAME)
        if not os.path.exists(path):
            return False
        with open(path) as f:
            self.load_state_dict(json.load(f))
        logger.info(
            f"Restored BestModelTracker: best_epoch={self.best_epoch} "
            f"best_step={self.best_step} best_metric={self.best_metric:.4e}"
        )
        return True


# ── Checkpoint optimisation helpers ──────────────────────────────────────────

def strip_checkpoint(src_path, dst_path=None, migrate_keys=True):
    """Create an inference-optimized checkpoint (model weights only).

    Removes optimizer state and epoch metadata. Optionally migrates legacy
    state-dict keys and strips ``_orig_mod.`` prefixes from compiled models.

    The output is a bare ``OrderedDict`` (not wrapped in a dict with a
    ``model_state_dict`` key). This is compatible with
    ``_BaseInference.from_pretrained`` which accepts both formats.

    Args:
        src_path: Path to the source training checkpoint.
        dst_path: Output path. Defaults to ``<src_path>.stripped.pt``.
        migrate_keys: Apply key migration and compiled-model fix if True.

    Returns:
        str: The output path.
    """
    if dst_path is None:
        dst_path = str(src_path) + ".stripped.pt"
    raw = torch.load(str(src_path), map_location="cpu", weights_only=True)
    state_dict = raw["model_state_dict"] if "model_state_dict" in raw else raw
    if migrate_keys:
        state_dict = _fix_compiled_state_dict(state_dict)
        state_dict = _migrate_state_dict(state_dict)
    torch.save(state_dict, dst_path)
    logger.debug(f"Stripped checkpoint saved to {dst_path}")
    return dst_path


def _prune_old_checkpoints(checkpoint_dir, keep_last_n=5, keep_every_n=10):
    """Keep the last *keep_last_n* epoch checkpoints plus every *keep_every_n*-th epoch.

    Files named ``best_model.pth`` and ``best_tracker.json`` are never removed.

    Args:
        checkpoint_dir: Directory containing epoch checkpoint files.
        keep_last_n: Number of most recent epoch checkpoints to keep (default 5).
        keep_every_n: Also keep checkpoints at every N-th epoch (default 10).
                      Set to 0 or None to disable.
    """
    result = _find_latest_checkpoint(checkpoint_dir)
    if result is None:
        return
    _, _, all_files, all_epochs = result
    paired = sorted(zip(all_epochs, all_files))
    if len(paired) <= keep_last_n:
        return

    keep_set = set(e for e, _ in paired[-keep_last_n:])
    if keep_every_n:
        keep_set.update(e for e, _ in paired if e % keep_every_n == 0)

    for ep, fname in paired:
        if ep not in keep_set:
            path = os.path.join(checkpoint_dir, fname)
            os.remove(path)
            logger.debug(f"Pruned old checkpoint: {fname}")


def _atomic_torch_save(obj, path):
    """Write ``path`` via a temp file so a crash cannot leave a truncated ckpt."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _training_state_dict(epoch, model, optimizer, step_in_epoch=0, is_epoch_end=True,
                         warmup_scheduler=None, extra=None):
    payload = {
        "epoch": epoch,
        "step_in_epoch": int(step_in_epoch),
        "is_epoch_end": bool(is_epoch_end),
        "model_state_dict": _unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if warmup_scheduler is not None:
        payload["warmup_scheduler_state_dict"] = warmup_scheduler.state_dict()
    if extra:
        payload.update(extra)
    return payload


def save_latest_checkpoint(
    epoch,
    model,
    optimizer,
    checkpoint_path,
    step_in_epoch=0,
    is_epoch_end=False,
    warmup_scheduler=None,
):
    """Overwrite ``latest.pth`` (resume source). Safe to call every N train steps."""
    os.makedirs(checkpoint_path, exist_ok=True)
    payload = _training_state_dict(
        epoch, model, optimizer,
        step_in_epoch=step_in_epoch,
        is_epoch_end=is_epoch_end,
        warmup_scheduler=warmup_scheduler,
    )
    latest_path = os.path.join(checkpoint_path, "latest.pth")
    _atomic_torch_save(payload, latest_path)
    return latest_path


def update_best_checkpoint(
    epoch,
    model,
    optimizer,
    checkpoint_path,
    val_metric,
    best_tracker,
    step_in_epoch=0,
    is_epoch_end=False,
    warmup_scheduler=None,
):
    """Write ``best_model.pth`` when ``val_metric`` improves. Does not write epoch.N.pth."""
    is_best = best_tracker.update(epoch, val_metric, step_in_epoch=step_in_epoch)
    if is_best:
        payload = _training_state_dict(
            epoch, model, optimizer,
            step_in_epoch=step_in_epoch,
            is_epoch_end=is_epoch_end,
            warmup_scheduler=warmup_scheduler,
        )
        best_path = os.path.join(checkpoint_path, "best_model.pth")
        _atomic_torch_save(payload, best_path)
        logger.info(
            f"New best model at epoch {epoch} step={step_in_epoch} "
            f"epoch_end={bool(is_epoch_end)} (metric={val_metric:.4e})"
        )
    best_tracker.save(checkpoint_path)
    return is_best


def save_checkpoint_optimized(
    epoch,
    model,
    optimizer,
    checkpoint_path,
    val_metric,
    best_tracker,
    keep_last_n=5,
    step_in_epoch=0,
    warmup_scheduler=None,
):
    """Save training checkpoint, update best model, and prune old files.

    This is the drop-in replacement for ``save_checkpoint_per_nth``.

    Args:
        epoch: Current epoch number.
        model: The model whose state is saved.
        optimizer: The optimizer whose state is saved.
        checkpoint_path: Directory for saving checkpoints.
        val_metric: Scalar validation metric for best-model comparison.
        best_tracker: A ``BestModelTracker`` instance.
        keep_last_n: Number of recent epoch checkpoints to keep (default 5).

    Returns:
        bool: True if this epoch is a new best.
    """
    payload = _training_state_dict(
        epoch, model, optimizer,
        step_in_epoch=step_in_epoch,
        is_epoch_end=True,
        warmup_scheduler=warmup_scheduler,
    )
    ckpt_file = os.path.join(checkpoint_path, f"epoch.{epoch:04}.pth")
    _atomic_torch_save(payload, ckpt_file)
    _atomic_torch_save(payload, os.path.join(checkpoint_path, "latest.pth"))

    # 2. Best model tracking
    is_best = best_tracker.update(epoch, val_metric)
    if is_best:
        best_path = os.path.join(checkpoint_path, "best_model.pth")
        _atomic_torch_save(payload, best_path)
        logger.info(f"New best model at epoch {epoch} (metric={val_metric:.4e})")
    best_tracker.save(checkpoint_path)

    # 3. Prune old epoch checkpoints
    _prune_old_checkpoints(checkpoint_path, keep_last_n=keep_last_n)

    return is_best


class WarmupConstantSchedule(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_steps, last_epoch=-1):
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(warmup_steps)
            return 1.0
        super(WarmupConstantSchedule, self).__init__(optimizer, lr_lambda, last_epoch=last_epoch)



def _find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint file and return (path, epoch, all_files, all_epochs).

    Only files matching the epoch.<N>.(pt|pth|pkl) naming convention are
    considered. Non-checkpoint files in the directory are silently ignored.

    Returns None if no matching checkpoint files are found.
    """
    all_files = os.listdir(checkpoint_dir)
    matches = [(f, int(m.group(1))) for f in all_files if (m := _EPOCH_PATTERN.match(f))]
    if not matches:
        return None
    matches.sort(key=lambda x: x[1])
    max_epoch = matches[-1][1]
    latest_path = os.path.join(checkpoint_dir, matches[-1][0])
    checkpoint_files = [f for f, _ in matches]
    epochs = [e for _, e in matches]
    return latest_path, max_epoch, checkpoint_files, epochs


def _fix_compiled_state_dict(state_dict):
    """Remove '_orig_mod.' prefix from compiled model state_dict keys."""
    if any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        logger.info("Detected compiled state_dict format. Auto-fixing keys...")
        return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    return state_dict


def _migrate_state_dict(state_dict):
    """Migrate old layer names to new names in state_dict keys.

    This function is idempotent: applying it to already-migrated keys
    is a no-op because old patterns do not appear in new key names.
    """
    new_sd, log = migrate_state_dict(state_dict)
    if log:
        logger.info(f"Migrated {len(log)} state_dict keys to new naming scheme.")
    return new_sd


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def filter_compatible_state_dict(model, state_dict):
    """Drop keys whose shape does not match (e.g. Recorr v1 FiLM → v2 pair FiLM).

    If any parameter of a top-level module mismatches, drop the whole module
    so a widened head cannot keep an old last layer (that would break
    zero-init identity: new fc1 + old fc2 is not Δw=0).
    """
    current = model.state_dict()
    out = {}
    skipped = []
    for k, v in state_dict.items():
        if k in current and tuple(current[k].shape) != tuple(v.shape):
            skipped.append(k)
            continue
        out[k] = v
    bad_prefixes = {k.split(".")[0] for k in skipped}
    for pref in bad_prefixes:
        extra = [k for k in list(out) if k == pref or k.startswith(pref + ".")]
        for k in extra:
            out.pop(k)
            if k not in skipped:
                skipped.append(k)
    return out, skipped


def load_init_checkpoint(model, config, location='cuda'):
    """Load exported pretrained weights when scratch_weights/ is empty.

    Missing keys (new Recorr modules) stay at their constructor init (zero for
    FiLM/gate). Unexpected keys are ignored. Shape-mismatched Recorr v1→v2
    keys are skipped rather than aborting the load.
    """
    init_from = config.get("engine", {}).get("init_from")
    if not init_from:
        return False
    config_stem = Path(init_from).stem if str(init_from).endswith(".yaml") else str(init_from)
    ckpt_path = Path(__file__).resolve().parent.parent / "checkpoints" / "SS" / config_stem / "model.pt"
    if not ckpt_path.exists():
        logger.warning(f"init_from={config_stem} requested but {ckpt_path} not found — training from scratch")
        return False
    logger.info(f"Initializing model weights from {ckpt_path}")
    checkpoint_dict = torch.load(str(ckpt_path), map_location=location, weights_only=True)
    state_dict = _fix_compiled_state_dict(checkpoint_dict)
    state_dict = _migrate_state_dict(state_dict)
    state_dict, skipped = filter_compatible_state_dict(model, state_dict)
    if skipped:
        logger.info(
            f"init_from skipped shape-mismatched keys: {skipped[:8]}"
            f"{'...' if len(skipped) > 8 else ''} ({len(skipped)} total)"
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.info(
            f"init_from missing keys (expected for Recorr heads): {missing[:12]}"
            f"{'...' if len(missing) > 12 else ''} ({len(missing)} total)"
        )
    if unexpected:
        logger.warning(
            f"init_from unexpected keys: {unexpected[:8]}"
            f"{'...' if len(unexpected) > 8 else ''} ({len(unexpected)} total)"
        )
    return True


def _resolve_resume_checkpoint(checkpoint_dir):
    """Prefer ``latest.pth`` (step or epoch) over the highest ``epoch.N.pth``."""
    latest_path = os.path.join(checkpoint_dir, "latest.pth")
    if os.path.isfile(latest_path):
        return latest_path
    result = _find_latest_checkpoint(checkpoint_dir)
    if result is None:
        return None
    return result[0]


def load_last_checkpoint_n_get_epoch(checkpoint_dir, model, optimizer=None, location='cuda',
                                     warmup_scheduler=None):
    """Load the latest checkpoint (model + optimizer state) from a given directory.

    Prefers ``latest.pth`` (updated every N train steps) so a crash mid-epoch
    does not lose the epoch. Mid-epoch files resume the same epoch from
    ``step_in_epoch``; epoch-end files start the next epoch.

    Returns:
        tuple: ``(start_epoch, start_step)``. If no checkpoint is found, ``(1, 0)``.
    """
    latest_path = _resolve_resume_checkpoint(checkpoint_dir)
    if latest_path is None:
        return 1, 0
    logger.info(f"Loaded Pretrained model from {latest_path} .....")
    try:
        checkpoint_dict = torch.load(latest_path, map_location=location, weights_only=True)
    except Exception:
        checkpoint_dict = torch.load(latest_path, map_location=location, weights_only=False)
    state_dict = _fix_compiled_state_dict(checkpoint_dict['model_state_dict'])
    state_dict = _migrate_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=False)
    if optimizer is not None and checkpoint_dict.get('optimizer_state_dict') is not None:
        optimizer.load_state_dict(checkpoint_dict['optimizer_state_dict'])
    if warmup_scheduler is not None and checkpoint_dict.get('warmup_scheduler_state_dict') is not None:
        warmup_scheduler.load_state_dict(checkpoint_dict['warmup_scheduler_state_dict'])
    epoch = int(checkpoint_dict['epoch'])
    step_in_epoch = int(checkpoint_dict.get('step_in_epoch', 0) or 0)
    is_epoch_end = checkpoint_dict.get('is_epoch_end', True)
    if is_epoch_end or step_in_epoch <= 0:
        return epoch + 1, 0
    logger.info(f"Resuming mid-epoch {epoch} from step {step_in_epoch}")
    return epoch, step_in_epoch


def sync_checkpoint_to_home(checkpoint_path, variant_short, config_name):
    """Export a stripped checkpoint to sr_corrnet/checkpoints/{variant}/{config_stem}/model.pt.

    Called automatically after each checkpoint save during training.
    Creates the target directory on first run if it does not exist.
    The exported file contains model weights only (no optimizer state).
    Silently skips if the source checkpoint is not found.

    Args:
        checkpoint_path: Source checkpoint directory (e.g., log/log_UMA_7ch/scratch_weights/).
        variant_short: Short variant name ("SS").
        config_name: Config filename (e.g., "UMA_7ch_varying_0_3spk.yaml").
    """
    # Prefer best_model.pth if available, otherwise use the latest epoch
    best_path = os.path.join(checkpoint_path, "best_model.pth")
    if os.path.exists(best_path):
        src_path = best_path
    else:
        result = _find_latest_checkpoint(checkpoint_path)
        if result is None:
            return
        src_path = result[0]

    config_stem = Path(config_name).stem
    home_dir = Path(__file__).resolve().parent.parent / "checkpoints" / variant_short / config_stem
    home_dir.mkdir(parents=True, exist_ok=True)
    dest = home_dir / "model.pt"
    strip_checkpoint(src_path, str(dest), migrate_keys=True)
    logger.info(f"Checkpoint exported: {src_path} -> {dest}")

    # Write metadata alongside the exported checkpoint
    import json
    from datetime import date
    src_name = Path(src_path).name
    epoch_match = _EPOCH_PATTERN.match(src_name)
    if epoch_match:
        epoch = int(epoch_match.group(1))
    else:
        # best_model.pth etc. — read epoch from inside the checkpoint
        raw = torch.load(str(src_path), map_location="cpu", weights_only=False)
        epoch = raw.get("epoch")
    metadata = {
        "variant": variant_short,
        "config": config_stem,
        "source_checkpoint": src_name,
        "epoch": epoch,
        "export_date": date.today().isoformat(),
    }
    meta_path = home_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.debug(f"Metadata saved to {meta_path}")


def step_scheduler(scheduler, epoch, start_scheduling, **kwargs):
    """Step the scheduler only when epoch > start_scheduling."""
    if epoch <= start_scheduling:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(kwargs.get('val_loss'))
    else:
        scheduler.step()

def model_params_mac_summary(model, input_shape, metrics, device):
    from torchinfo import summary as summary_
    from ptflops import get_model_complexity_info
    from thop import profile

    # ptflpos
    if 'ptflops' in metrics:
        MACs_ptflops, params_ptflops = get_model_complexity_info(model, (*input_shape,), print_per_layer_stat=False, verbose=False) # (num_samples,)
        MACs_ptflops, params_ptflops = MACs_ptflops.replace(" MMac", ""), params_ptflops.replace(" M", "")
        logger.info(f"ptflops: MACs: {MACs_ptflops}, Params: {params_ptflops}")

    # thop
    if 'thop' in metrics:
        input = torch.randn(1, *input_shape).to(device)
        MACs_thop, params_thop = profile(model, inputs=input, verbose=False)
        MACs_thop, params_thop = MACs_thop/1e9, params_thop/1e6
        logger.info(f"thop: MACs: {MACs_thop} GMac, Params: {params_thop}")
    
    # torchinfo
    if 'torchinfo' in metrics:
        model_profile = summary_(model, input_size=(1, *input_shape), verbose=0)
        MACs_torchinfo, params_torchinfo = model_profile.total_mult_adds/1e9, model_profile.total_params/1e6
        logger.info(f"torchinfo: MACs: {MACs_torchinfo} GMac, Params: {params_torchinfo}")


    # MEASURE PERFORMANCE
    # starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # repetitions = 500
    # repetitions2 = 500
    # timings = np.zeros((repetitions,1))
    # torch.set_num_threads(1)
    # with torch.no_grad():
    #     for rep in range(repetitions+repetitions2):
    #         if rep > repetitions:
    #             starter.record()
    #             _ = model(dummy_input)
    #             ender.record()
    #             # WAIT FOR GPU SYNC
    #             torch.cuda.synchronize()
    #             curr_time = starter.elapsed_time(ender)
    #             timings[rep-repetitions2] = curr_time
    # logger.info(f"Timing: {timings.mean()}")


def create_sampler(dataset_size, num_samples):
    indices = list(range(dataset_size))
    np.random.shuffle(indices)
    sampled_indices = indices[:num_samples]
    return torch.utils.data.SubsetRandomSampler(sampled_indices)


def _base_dataset_and_weights(dataset):
    """Return (root_dataset, per-index weights) unwrapping Subset if needed."""
    if isinstance(dataset, torch.utils.data.Subset):
        root = dataset.dataset
        w = getattr(root, "sample_weights", None)
        if w is None:
            return root, None
        idx = torch.as_tensor(dataset.indices, dtype=torch.long)
        return root, w[idx]
    return dataset, getattr(dataset, "sample_weights", None)


class _SkipPrefixSampler(torch.utils.data.Sampler):
    """Skip the first ``skip`` yields of ``base`` without loading those examples."""

    def __init__(self, base, skip):
        self.base = base
        self.skip = max(0, int(skip))

    def __iter__(self):
        for i, idx in enumerate(self.base):
            if i >= self.skip:
                yield idx

    def __len__(self):
        return max(0, len(self.base) - self.skip)


def create_dataloader_with_sampler(
    _dataloader,
    subset_conf,
    loader_config,
    distributed=False,
    rank=0,
    world_size=1,
    epoch=0,
    override_num_samples=None,
    skip_batches=0,
    subset_seed=None,
):
    """Return a DataLoader with optional subset / N-weighted / DistributedSampler.

    When ``dataset.sample_weights`` is set, draws ``num_per_epoch`` indices with
    replacement (shared seed across ranks), then shards with DistributedSampler.

    ``subset_seed``: if set, used instead of ``epoch * 1000 + 17`` so a valid
    subset can be identical across mid-epoch and end-of-epoch evals (and
    across epochs). Valid draws then use without-replacement sampling.
    """
    from sr_corrnet.utils import util_dist

    ddp_active = util_dist.get_world_size() > 1
    dataset = _dataloader.dataset
    root, sample_weights = _base_dataset_and_weights(dataset)

    num_samples = override_num_samples
    if num_samples is None and subset_conf.get("subset"):
        num_samples = subset_conf["num_per_epoch"]

    loader_kwargs = dict(loader_config)
    loader_kwargs.pop("shuffle", None)
    # torchrun processes already initialized CUDA; DataLoader fork-workers hang/crash.
    if ddp_active and loader_kwargs.get("num_workers", 0) > 0:
        if rank == 0:
            logger.warning(
                f"Forcing num_workers=0 (config had {loader_kwargs['num_workers']}); "
                "DataLoader workers are incompatible with torchrun after CUDA init."
            )
        loader_kwargs["num_workers"] = 0
    loader_kwargs.pop("persistent_workers", None)
    loader_kwargs.pop("prefetch_factor", None)

    seed = int(subset_seed) if subset_seed is not None else int(epoch) * 1000 + 17
    replacement = subset_seed is None

    if sample_weights is not None:
        n_draw = int(num_samples) if num_samples is not None else len(dataset)
        n_draw = max(1, n_draw)
        n_pop = int(sample_weights.numel())
        if (not replacement) and n_draw > n_pop:
            replacement = True
        g = torch.Generator()
        g.manual_seed(seed)
        probs = sample_weights.double()
        probs = probs / probs.sum().clamp(min=1e-12)
        drawn = torch.multinomial(probs, n_draw, replacement=replacement, generator=g)
        if isinstance(dataset, torch.utils.data.Subset):
            base_idx = torch.as_tensor(dataset.indices, dtype=torch.long)[drawn]
            dataset = torch.utils.data.Subset(root, base_idx.tolist())
        else:
            dataset = torch.utils.data.Subset(root, drawn.tolist())
    elif num_samples is not None and int(num_samples) < len(dataset):
        g = torch.Generator()
        g.manual_seed(seed)
        n = int(num_samples)
        indices = torch.randperm(len(dataset), generator=g)[:n].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)

    skip_batches = max(0, int(skip_batches or 0))
    if distributed and world_size > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        sampler.set_epoch(epoch)
        if skip_batches:
            sampler = _SkipPrefixSampler(sampler, skip_batches)
        return torch.utils.data.DataLoader(
            dataset=dataset,
            collate_fn=_dataloader.collate_fn,
            sampler=sampler,
            shuffle=False,
            **loader_kwargs,
        )
    if skip_batches:
        n = len(dataset)
        indices = list(range(skip_batches, n))
        dataset = torch.utils.data.Subset(dataset, indices)
    return torch.utils.data.DataLoader(
        dataset=dataset,
        collate_fn=_dataloader.collate_fn,
        shuffle=True,
        **loader_kwargs,
    )


def setup_logging(config_name, base_dir, model, optimizer, device, engine_mode="train",
                  config=None, rank=0, warmup_scheduler=None, **writer_kwargs):
    """Create log directories, checkpoint path, and TensorBoard writer.

    - train: loads from scratch_weights/ (includes optimizer state for resume).
      If scratch is empty and engine.init_from is set, load that exported ckpt.
    - test/inference: loads from checkpoints/{variant}/{config}.pt
    """
    from sr_corrnet.utils import util_writer
    log_base = f"log/log_{Path(config_name).stem}"
    ckpt_path = os.path.join(base_dir, log_base, "scratch_weights")
    os.makedirs(ckpt_path, exist_ok=True)
    tb_path = os.path.join(base_dir, log_base, "tensorboard")
    if rank == 0:
        writer = util_writer.MyWriter(logdir=tb_path, **writer_kwargs)
    else:
        writer = None

    start_step = 0
    if engine_mode == "train":
        start_epoch, start_step = load_last_checkpoint_n_get_epoch(
            ckpt_path, model, optimizer, location=device,
            warmup_scheduler=warmup_scheduler,
        )
        if start_epoch == 1 and start_step == 0 and config is not None:
            load_init_checkpoint(model, config, location=device)
    else:
        variant_short = Path(base_dir).name.replace("SR_CorrNet_", "")
        config_stem = Path(config_name).stem
        exported = Path(__file__).resolve().parent.parent / "checkpoints" / variant_short / config_stem / "model.pt"

        if exported.exists():
            logger.info(f"Loading checkpoint from {exported}")
            checkpoint_dict = torch.load(str(exported), map_location=device, weights_only=True)
            state_dict = _fix_compiled_state_dict(checkpoint_dict)
            state_dict = _migrate_state_dict(state_dict)
            model.load_state_dict(state_dict, strict=False)
        else:
            logger.warning(f"No checkpoint at {exported}, falling back to scratch_weights/")
            load_last_checkpoint_n_get_epoch(ckpt_path, model, optimizer, location=device)
        start_epoch = 1

    return ckpt_path, writer, start_epoch, start_step


def setup_optimizer_and_scheduler(model, config):
    """Create optimizer, warmup scheduler, and main scheduler from config."""
    engine_cfg = config["engine"]
    optim_cls = getattr(torch.optim, engine_cfg["optimizer"]["name"])
    sched_cls = getattr(torch.optim.lr_scheduler, engine_cfg["scheduler"]["name"])
    opt_kwargs = dict(engine_cfg["optimizer"].get(engine_cfg["optimizer"]["name"], {}))
    recorr_lr_scale = float(engine_cfg.get("optimizer", {}).get("recorr_lr_scale", 1.0) or 1.0)
    rxs_lr_scale = float(engine_cfg.get("optimizer", {}).get("rxs_lr_scale", 3.0) or 1.0)
    prefixes = ()
    if getattr(model, "recorr_enabled", False):
        prefixes = tuple(model.recorr_trainable_prefixes())
    wd = float(opt_kwargs.get("weight_decay", 0.0) or 0.0)
    lr = float(opt_kwargs.get("lr", 1.0e-4))
    rxs_pref = ("rxs_head", "rxs_head_final")
    whead_pref = ("recorr_whead",)
    inj_pref = ("recorr_film_mod", "recorr_gate")
    use_groups = bool(prefixes) and (
        wd > 0.0 or recorr_lr_scale != 1.0 or rxs_lr_scale != 1.0
    )
    if use_groups:
        decay, rxs, whead, inj = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(name == k or name.startswith(k + ".") for k in rxs_pref):
                rxs.append(p)
            elif any(name == k or name.startswith(k + ".") for k in whead_pref):
                whead.append(p)
            elif any(name == k or name.startswith(k + ".") for k in inj_pref):
                inj.append(p)
            else:
                decay.append(p)
        base = {k: v for k, v in opt_kwargs.items() if k not in ("weight_decay", "lr")}
        groups = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": wd})
        if rxs:
            groups.append({"params": rxs, "lr": lr * rxs_lr_scale, "weight_decay": 0.0})
        if whead:
            groups.append({"params": whead, "lr": lr, "weight_decay": 0.0})
        if inj:
            groups.append({"params": inj, "lr": lr * recorr_lr_scale, "weight_decay": 0.0})
        optimizer = optim_cls(groups, **base) if groups else optim_cls(model.parameters(), **opt_kwargs)
    else:
        optimizer = optim_cls(model.parameters(), **opt_kwargs)
    warmup = WarmupConstantSchedule(optimizer, **engine_cfg["scheduler"]["WarmupConstantSchedule"])
    scheduler = sched_cls(optimizer, **engine_cfg["scheduler"].get(engine_cfg["scheduler"]["name"], {}))
    return optimizer, warmup, scheduler


# ── Logging utilities ────────────────────────────────────────────────────────

_LOG_SCALE_KEYS = {'SISNRi', 'SDR', 'SDRi', 'PESQ', 'STOI', 'rxs_cos', 'pres_acc'}

PBAR_FMT = '{desc}: {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'


def format_pbar(dict_loss):
    """Format dict for tqdm postfix: .2e default, .3f for log-scale (dB) metrics."""
    return {
        k: (f"{v:.3f}" if k in _LOG_SCALE_KEYS else f"{v:.2e}")
        for k, v in dict_loss.items()
    }


def log_scalars_to_tb(writer, metric_dict, epoch):
    """Log each key in metric_dict as an individual TensorBoard scalar.

    Keys should use 'group/partition' format (e.g., 'Loss/train', 'PESQ/valid')
    so TensorBoard auto-groups them into separate charts.
    """
    if writer is None:
        return
    for tag, value in metric_dict.items():
        writer.add_scalar(tag, value, epoch)
    writer.flush()


def format_epoch_log(config_name, epoch, stage, metrics, elapsed_sec, suffix=""):
    """Build a single epoch log line.

    Args:
        config_name: YAML config stem for identification.
        epoch: Current epoch number.
        stage: 'TRAIN', 'VALID', etc.
        metrics: dict of {key: value} to display.
        elapsed_sec: Wall-clock seconds for this stage.
        suffix: Optional trailing text such as ' (improved)'.
    """
    header = f"[{config_name}]\n[Epoch {epoch}] {stage} ({elapsed_sec:.1f}s){suffix}"
    metric_parts = []
    for k, v in metrics.items():
        if k in _LOG_SCALE_KEYS:
            metric_parts.append(f"{k}={v:.3f}")
        else:
            metric_parts.append(f"{k}={v:.2e}")
    metric_str = " | ".join(metric_parts)
    return f"{header}{metric_str}"
