import os
import numpy as np
import torch
import torch.nn as nn
import time
import soundfile as sf
from pathlib import Path

from loguru import logger
from tqdm import tqdm
from sr_corrnet.utils import util_engine, util_stft, util_dist
from sr_corrnet.utils.util_engine import format_pbar, format_epoch_log, log_scalars_to_tb, PBAR_FMT, BestModelTracker
from sr_corrnet.utils.decorators import logger_wraps
from torch.nn.functional import binary_cross_entropy_with_logits as bce_loss_logit
from .loss import PIT_SISNR_time, PIT_SISNR_mag, PIT_SISNRi, recorr_rxs_loss
from mir_eval.separation import bss_eval_sources


# @logger_wraps()
class Engine(object):
    def __init__(self, args, config, model, dataloaders, gpuid, device,
                 local_rank=0, world_size=1, gpu_id=None):
        
        ''' Default setting '''
        self.config = config
        self.device = device
        self.gpuid = gpuid
        self.local_rank = local_rank
        self.world_size = world_size
        self.gpu_id = gpu_id if gpu_id is not None else gpuid[0]
        self.is_main = util_dist.is_main_process()
        self.distributed = world_size > 1
        self.model = model.to(self.device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.loader_config = config["dataloader"]
        self.ref_ch = config["dataset"]["ref_ch"]
        self.max_n_spks = config["max_n_spks"]
        self.fs = config["dataset"]["synthesis_config"]["sampling_rate"]
        if args.engine_mode == "train":
            self.train_loaders = dataloaders.pop("train")
        self.dev_loaders = dataloaders
        self.use_SepRe = True if config["N_Dec"] > 0 else False
        self.subset_conf = {}
        self.subset_conf["train"] = config["dataset"]["subset_conf"]["train"]
        self.subset_conf["valid"] = config["dataset"]["subset_conf"]["valid"]

        self.loss = PIT_SISNR_time(scale_inv=True, device=self.device)
        self.loss_mag = PIT_SISNR_mag(scale_inv=True, device=self.device)
        self.sisnri = PIT_SISNRi(scale_inv=True, device=self.device)
        self.main_optimizer, self.warmup_scheduler, self.main_scheduler = util_engine.setup_optimizer_and_scheduler(self.model, config)

        self.stft = util_stft.STFT(**config['stft'], device=self.device, normalize=True)
        self.istft = util_stft.iSTFT(**config['stft'], device=self.device, normalize=True)
        
        self.config_name = args.config if hasattr(args, 'config') else 'default'
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.checkpoint_path, self.writer, self.start_epoch, self.start_step = util_engine.setup_logging(
            self.config_name, base_dir, self.model, self.main_optimizer, self.device,
            engine_mode=args.engine_mode, config=config, rank=self.local_rank,
            warmup_scheduler=self.warmup_scheduler,
            sr=self.fs, n_fft=256, n_hop=128)

        self.best_tracker = BestModelTracker(mode="min")
        if self.is_main:
            self.best_tracker.restore(self.checkpoint_path)

        rl = self.config.get("engine", {}).get("recorr_loss", {}) or {}
        self.rxs_loss_weight = float(rl.get("weight", 0.4))
        self.rxs_autoscale_steps = int(rl.get("autoscale_steps", 16))
        self.rxs_target_frac = float(rl.get("target_frac", 0.12))
        self.rxs_max_weight = float(rl.get("max_weight", 1.0))
        self.rxs_min_weight = float(rl.get("min_weight", 0.05))
        self.rxs_balance = str(rl.get("balance", "fixed"))
        self.rxs_ema_momentum = float(rl.get("ema_momentum", 0.99))
        self.pass1_loss_weight = float(rl.get("pass1_loss_weight", 0.0))
        self.pres_loss_weight = float(rl.get("pres_loss_weight", 1.0))
        self._rxs_scale_buf = []
        self._ema_lse = None
        self._ema_lrxs = None
        self._rxs_autoscale_done = (
            self.rxs_autoscale_steps <= 0 or self.rxs_balance in ("batch", "ema")
        )
        bare_init = util_dist.unwrap_model(self.model)
        if getattr(bare_init, "recorr_freeze_backbone", False):
            n_train = bare_init.apply_backbone_freeze()
            if self.is_main:
                logger.info(f"Recorr freeze_backbone: {n_train} trainable Recorr params")

        if self.is_main and not self.distributed:
            util_engine.model_params_mac_summary(
                model=self.model,
                input_shape=self.config["engine"]["check_compute_len"],
                metrics=['ptflops', 'thop', 'torchinfo'],
                device=self.device
            )
        self.model = util_dist.wrap_ddp(self.model, self.device, self.gpu_id)
        # Caching allocator / NCCL grow to the per-process fraction and do not
        # give it back. The train graph is ~13–16 GB; a 0.50 cap on 96 GB cards
        # reserved ~48 GB without changing numerics. Cap by GB instead.
        self._set_cuda_memory_cap()
        torch.cuda.empty_cache()
        util_dist.barrier()

        if self.is_main:
            logger.info(f"Clip gradient by 2-norm {self.config['engine']['clip_norm']}")
            if getattr(util_dist.unwrap_model(self.model), "recorr_enabled", False):
                bare = util_dist.unwrap_model(self.model)
                logger.info(
                    f"Recorr enabled: v{bare.recorr_version} start_stage={bare.recorr_start_stage} "
                    f"film={bare.recorr_film} filter_residual={bare.recorr_filter_residual} "
                    f"pair={bare.recorr_pair_inject} predict_rxs={bare.recorr_predict_rxs} "
                    f"supervise={bare.recorr_supervise_mode} plugin={bare.recorr_plugin_consistency} "
                    f"rxs_balance={self.rxs_balance} pres_loss_weight={self.pres_loss_weight} "
                    f"detach_rxs_head={getattr(bare, 'recorr_detach_rxs_head', False)} "
                    f"gate_r_bias={getattr(bare, 'recorr_gate_r_bias', 0.0)} "
                    f"inject_after_steps={getattr(bare, 'recorr_inject_after_steps', 0)} "
                    f"wiener_cond_filter={getattr(bare, 'recorr_wiener_branch', False)} "
                    f"smooth_frames={getattr(bare, 'recorr_smooth_frames', 0)} "
                    f"diag_load={getattr(bare, 'recorr_diag_load', 0.0)} "
                    f"teacher_force_steps={getattr(bare, 'recorr_teacher_force_steps', 0)} "
                    f"plugin_from_est={getattr(bare, 'recorr_plugin_from_est', False)} "
                    f"detach_r_filter={getattr(bare, 'recorr_detach_r_filter', True)}"
                )
            if self.distributed:
                logger.info(f"DDP enabled: world_size={self.world_size}, gpus={self.gpuid}")
            if self.start_step:
                logger.info(f"Resume mid-epoch: epoch={self.start_epoch} skip_steps={self.start_step}")


    def _set_cuda_memory_cap(self):
        """Limit reserved VRAM. Does not change the compute graph or losses."""
        cap_gb = float(self.config.get("engine", {}).get("cuda_memory_cap_gb", 24.0))
        try:
            props = torch.cuda.get_device_properties(self.gpu_id)
            total = float(props.total_memory)
            fraction = min(0.95, max(0.05, (cap_gb * (1024.0 ** 3)) / total))
            torch.cuda.set_per_process_memory_fraction(fraction, device=self.gpu_id)
            if self.is_main:
                logger.info(
                    f"CUDA memory cap {cap_gb:.1f} GB "
                    f"({fraction:.2f} of {total / (1024.0 ** 3):.1f} GB)"
                )
        except Exception:
            logger.warning(f"could not set CUDA memory cap to {cap_gb} GB")

    def _cuda_mem_gb(self):
        if not torch.cuda.is_available():
            return 0.0, 0.0
        alloc = torch.cuda.max_memory_allocated(self.device) / 1e9
        reserved = torch.cuda.max_memory_reserved(self.device) / 1e9
        return alloc, reserved


    # @logger_wraps()
    def _extractor(self, mixture, target, presence=None, n_spks=None):
        # mixture: B, L, M or B, L
        if len(mixture.shape) == 2:
            mixture = mixture.unsqueeze(1)  # B, M, L
        elif len(mixture.shape) == 3:
            mixture = mixture.permute(0, 2, 1) # B, M, L
        std = mixture.std(dim=-1, keepdim=True).clamp_min(1.0e-6)
        mixture = mixture / std
        target_stft = [self.stft(t.to(self.device), cplx=True) for t in target] # [B, F, T]
        mixture_stft = self.stft(mixture.to(self.device), cplx=True) # B, F, T
        model_input = torch.cat([torch.real(mixture_stft), torch.imag(mixture_stft)],dim=1) # B, M*2, F, T
        if presence is not None:
            presence = presence.to(self.device)
        if n_spks is not None:
            n_spks = n_spks.to(self.device)

        return {'mix_stft': mixture_stft, 'target_stft': target_stft,
                'model_input': model_input, 'presence': presence, 'n_spks': n_spks}


    def calculate_loss(self, 
                       estim_stft, 
                       target_stft, 
                       mixture_stft,
                       estim_stft_aux_list=None,
                       estim_pres=None,
                       presence=None,
                       n_spks=None,
                       cal_SDRi=False,
                       compute_sisnri=True
                       ):
        cur_acc = None
        cur_loss_aux = None
        cur_loss_pres = None

        estim_stft = [torch.complex(e[...,0], e[...,1]) for e in estim_stft]  # [B, F, T]
        estim_src = [self.istft(e.squeeze(1), cplx=True) for e in estim_stft]
        target_src = [self.istft(t, cplx=True).to(self.device) for t in target_stft]
        cur_loss_main, perm_idx = self.loss(estim_src, target_src, return_perm_idx=True)
        
        if estim_pres is not None:
            logits = torch.nan_to_num(estim_pres["logits"], nan=0.0, posinf=20.0, neginf=-20.0)
            cur_loss_pres = bce_loss_logit(logits, presence)
            estim_num = (estim_pres["probs"] > 0.5).int().sum(-1)
            cur_acc = (estim_num == n_spks).float().mean()
            if estim_pres["split_res"] is not None:
                estim_res = [torch.complex(e[...,0], e[...,1]) for e in estim_pres["split_res"]]  # [B, F, T]
                estim_res = [self.istft(e.squeeze(1), cplx=True) for e in estim_res]
                cur_loss_c_res = [torch.nan_to_num(estim_res_.abs(), nan=0.0, posinf=1.0e3).mean() for estim_res_ in estim_res]
                cur_loss_c_res = sum(cur_loss_c_res) / len(cur_loss_c_res)
                cur_loss_pres += cur_loss_c_res

        if self.use_SepRe and estim_stft_aux_list is not None:
            cur_loss_aux = []
            for estim_stft_aux in estim_stft_aux_list:
                estim_stft_aux = [torch.complex(e[...,0], e[...,1]) for e in estim_stft_aux]  # [B, F, T]
                estim_src_aux = [self.istft(e.squeeze(1), cplx=True) for e in estim_stft_aux]
                # Time-domain + prior perm: mag-STFT aux was a large extra graph on 4/5mix.
                cur_loss_aux.append(self.loss(estim_src_aux, target_src, prior_idx=perm_idx))
            cur_loss_aux = sum(cur_loss_aux)/len(cur_loss_aux)

        cur_sisnri = None
        input = None
        if compute_sisnri or cal_SDRi:
            input = self.istft(mixture_stft[:,self.ref_ch], cplx=True)
            if compute_sisnri:
                cur_sisnri = self.sisnri(estim_src, target_src, input)

        def calculate_SDR():
            estims = torch.stack(estim_src, dim=0).squeeze(1)
            targets = torch.stack(target_src, dim=0).squeeze(1)
            estims = estims.cpu().data.numpy()
            targets = targets.cpu().data.numpy()
            inputs = torch.cat([input, input], dim=0)
            inputs = inputs.cpu().data.numpy()
            sdr_out, _, _, _ = bss_eval_sources(targets, estims)
            sdr_in, _, _, _ = bss_eval_sources(targets, inputs)                
            
            return sdr_out.mean(), sdr_in.mean()
        
        sdr_out, sdr_in = calculate_SDR() if cal_SDRi else (None, None)
        cur_loss_rxs = self._rxs_supervision(target_stft, perm_idx)

        return cur_loss_main, cur_loss_aux, cur_sisnri, cur_loss_pres, cur_acc, sdr_out, sdr_in, cur_loss_rxs

    def _recorr_extra_losses(self, estim_stft, target_stft, mixture_stft):
        """Pass-1 PIT SI-SNR so r̂ is trained (pass-2 r(Ŷ0) is detached).

        No mixture consistency (sum of estimates is not the mixture).
        """
        extra = None
        pack = getattr(util_dist.unwrap_model(self.model), "last_recorr", None)
        if pack and pack.get("est_pass1") is not None and self.pass1_loss_weight > 0:
            y0 = pack["est_pass1"]
            e0 = [
                self.istft(torch.complex(y[..., 0], y[..., 1]).squeeze(1), cplx=True)
                for y in y0
            ]
            t0 = [self.istft(t, cplx=True).to(self.device) for t in target_stft]
            lp1 = self.loss(e0, t0)
            if torch.isfinite(lp1):
                extra = self.pass1_loss_weight * lp1
        return extra

    def _rxs_supervision(self, target_stft, perm_idx):
        bare = util_dist.unwrap_model(self.model)
        if not getattr(bare, "recorr_supervise_rxs", False):
            return None
        pack = getattr(bare, "last_recorr", None)
        if not pack:
            return None
        z_star = bare.oracle_rxs(target_stft)
        if z_star is None:
            return None
        pred = pack.get("rxs_final")
        if pred is not None and pred.shape[:2] != z_star.shape[:2]:
            return None
        plugin_w = bare.rxs_plugin_weight if bare.recorr_plugin_consistency else 0.0
        try:
            return recorr_rxs_loss(
                pack, z_star, perm_idx,
                bare.rxs_stage_weights, bare.rxs_final_weight, plugin_w,
            )
        except Exception:
            return None
               

            
    

    def logging_sample(self, estim_stft, target_stft, mixture, epoch, n_spks):
        if self.writer is None:
            return
        estim_stft = [torch.complex(e[...,0], e[...,1]) for e in estim_stft]  # [B, F, T]
        target_src = [self.istft(t, cplx=True).to(self.device) for t in target_stft]
        estim_src = [self.istft(e.squeeze(1), cplx=True) for e in estim_stft]
        mixture_sample = mixture[0,:,self.ref_ch]  if len(mixture.shape) == 3 else mixture[0]
        self.writer.log_wav2spec(mixture_sample, "noisy", epoch)
        self.writer.log_audio(mixture_sample, 'noisy_audio', epoch)
        for i in range(n_spks[0].item() if isinstance(n_spks, torch.Tensor) else n_spks):
            self.writer.log_wav2spec(target_src[i][0], f"clean_{i}", epoch)
            self.writer.log_audio(target_src[i][0], f'clean_audio_{i}', epoch)
            self.writer.log_wav2spec(estim_src[i][0], f"estim_{i}", epoch)
            self.writer.log_audio(estim_src[i][0], f'estim_audio_{i}', epoch)


    def _dummy_loss(self):
        """Finite 0-loss that touches every param so DDP allreduce stays in sync."""
        loss = None
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            term = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0
            loss = term if loss is None else loss + term
        if loss is None:
            loss = torch.zeros((), device=self.device, requires_grad=True)
        return loss

    def _train(self, _dataloader, epoch):
        skip_batches = self.start_step if epoch == self.start_epoch else 0
        save_every = int(self.config["engine"].get("save_every_n_steps", 0) or 0)
        valid_every = int(self.config["engine"].get("validate_every_n_steps", 0) or 0)
        dataloader = util_engine.create_dataloader_with_sampler(
            _dataloader, self.subset_conf["train"], self.loader_config,
            distributed=self.distributed, rank=self.local_rank,
            world_size=self.world_size, epoch=epoch, skip_batches=skip_batches)

        self.model.train()
        tot_loss = tot_loss_aux = tot_loss_pres = tot_loss_rxs = tot_rxs_cos = 0
        tot_acc_pres = n_batch = n_finite = n_drop_aux = n_dummy = 0
        n_rxs = 0
        pbar = tqdm(total=len(dataloader), unit='batch', desc='TRAIN', colour="YELLOW",
                    dynamic_ncols=True, bar_format=PBAR_FMT, disable=not self.is_main)
        for batch in dataloader:
            key, mixture, target = batch['key'], batch['mixture'], batch['target']
            n_spks, presence = batch['n_spks'], batch['pres_label']
            # Scheduler learning rate for warm-up (Iteration-based update for transformers)
            if epoch == 1: self.warmup_scheduler.step()
            w_aux = 0.5*(0.95)**(epoch-100) if epoch > 100 else 0.5

            # feature pre-processing
            feat = self._extractor(mixture, target, presence, n_spks)
            mixture_stft, target_stft, model_input = feat['mix_stft'], feat['target_stft'], feat['model_input']
            presence, n_spks = feat['presence'], feat['n_spks']
            bare = util_dist.unwrap_model(self.model)
            bare._train_step = (epoch - 1) * len(dataloader) + n_batch
            if n_batch == 0 and self.is_main:
                alloc, reserved = self._cuda_mem_gb()
                logger.info(
                    f"first train batch: n_spks={int(n_spks[0].item())} "
                    f"T_wav={mixture.shape[-1] if mixture.dim()==2 else mixture.shape[1]} "
                    f"alloc={alloc:.2f}GB reserved={reserved:.2f}GB "
                    f"inject_active={bare._inject_active()} train_step={bare._train_step}"
                )
            self.main_optimizer.zero_grad()
            # Oracle S is not a filter input. Engine keeps target_stft for L_rxs.
            estim_stft, estim_stft_aux_list, estim_pres = self.model(
                model_input, aux_loss=self.use_SepRe, n_spks=n_spks,
            )

            cur_loss_list = self.calculate_loss(estim_stft, target_stft, mixture_stft, estim_stft_aux_list, 
                                                estim_pres=estim_pres, presence=presence, n_spks=n_spks,
                                                compute_sisnri=False)
            cur_loss_main, cur_loss_aux, cur_sisnri, cur_loss_pres, cur_acc, sdr_out, sdr_in, cur_loss_rxs = cur_loss_list

            main_ok = torch.isfinite(cur_loss_main)
            aux_ok = (not self.use_SepRe) or (cur_loss_aux is not None and torch.isfinite(cur_loss_aux))
            pres_ok = estim_pres is None or (cur_loss_pres is not None and torch.isfinite(cur_loss_pres))
            rxs_ok = cur_loss_rxs is not None and torch.isfinite(cur_loss_rxs)

            if main_ok:
                cur_loss = cur_loss_main
                if self.use_SepRe:
                    if aux_ok:
                        cur_loss = cur_loss + w_aux * cur_loss_aux
                    else:
                        # Keep aux params in the DDP graph with zero contribution.
                        cur_loss = cur_loss + torch.nan_to_num(cur_loss_aux, nan=0.0) * 0
                        n_drop_aux += 1
                if estim_pres is not None:
                    if pres_ok:
                        cur_loss = cur_loss + self.pres_loss_weight * cur_loss_pres
                    else:
                        cur_loss = cur_loss + torch.nan_to_num(cur_loss_pres, nan=0.0) * 0
                if rxs_ok:
                    w_rxs = self.rxs_loss_weight
                    if self.rxs_balance == "batch":
                        # Keep L_rxs ~ target_frac of |L_se| on this batch so mixed-N
                        # |L_se|~5 cannot be dominated by a 2mix-probe w=1.
                        lse_abs = abs(float(cur_loss_main.detach().item()))
                        lrxs = float(cur_loss_rxs.detach().item())
                        w_rxs = min(
                            self.rxs_max_weight,
                            max(self.rxs_min_weight, self.rxs_target_frac * lse_abs / (lrxs + 1.0e-8)),
                        )
                        self.rxs_loss_weight = w_rxs
                    elif self.rxs_balance == "ema":
                        lse_abs = abs(float(cur_loss_main.detach().item()))
                        lrxs = float(cur_loss_rxs.detach().item())
                        m = self.rxs_ema_momentum
                        if self._ema_lse is None:
                            self._ema_lse = lse_abs
                            self._ema_lrxs = lrxs
                        else:
                            self._ema_lse = m * self._ema_lse + (1.0 - m) * lse_abs
                            self._ema_lrxs = m * self._ema_lrxs + (1.0 - m) * lrxs
                        w_rxs = min(
                            self.rxs_max_weight,
                            max(
                                self.rxs_min_weight,
                                self.rxs_target_frac * self._ema_lse / (self._ema_lrxs + 1.0e-8),
                            ),
                        )
                        self.rxs_loss_weight = w_rxs
                    elif (not self._rxs_autoscale_done) and self.is_main:
                        lse_abs = abs(float(cur_loss_main.detach().item()))
                        lrxs = float(cur_loss_rxs.detach().item())
                        # Skip collapsed / dummy-scale SI-SNR so mixed-N minibatches
                        # do not pin w_rxs to the floor.
                        if lse_abs >= 3.0 and lrxs > 1.0e-4:
                            sug = self.rxs_target_frac * lse_abs / (lrxs + 1.0e-8)
                            self._rxs_scale_buf.append(min(self.rxs_max_weight, max(self.rxs_min_weight, sug)))
                        if len(self._rxs_scale_buf) >= self.rxs_autoscale_steps:
                            mid = sorted(self._rxs_scale_buf)[len(self._rxs_scale_buf) // 2]
                            self.rxs_loss_weight = float(mid)
                            self._rxs_autoscale_done = True
                            logger.info(
                                f"Recorr L_rxs weight autoscaled to {self.rxs_loss_weight:.4f} "
                                f"(target_frac={self.rxs_target_frac}, "
                                f"buf={[round(x, 3) for x in self._rxs_scale_buf[:8]]}...)"
                            )
                            w_rxs = self.rxs_loss_weight
                    cur_loss = cur_loss + w_rxs * cur_loss_rxs
                    tot_loss_rxs += cur_loss_rxs.item()
                    n_rxs += 1
                    pack = getattr(util_dist.unwrap_model(self.model), "last_recorr", None)
                    if pack and pack.get("rxs_cos") is not None:
                        tot_rxs_cos += float(pack["rxs_cos"])
                else:
                    pack = getattr(util_dist.unwrap_model(self.model), "last_recorr", None)
                    if pack:
                        keep = None
                        for t in list(pack.get("rxs_stages") or []) + [pack.get("rxs_final"), pack.get("rxs_plugin")]:
                            if t is None:
                                continue
                            keep = t.mean() * 0 if keep is None else keep + t.mean() * 0
                        if keep is not None:
                            cur_loss = cur_loss + keep
                extra = self._recorr_extra_losses(estim_stft, target_stft, mixture_stft)
                if extra is not None:
                    cur_loss = cur_loss + extra
                tot_loss += cur_loss_main.item()
                n_finite += 1
                if estim_pres is not None and pres_ok:
                    tot_loss_pres += cur_loss_pres.item()
                    tot_acc_pres += cur_acc.item()
                if self.use_SepRe and aux_ok:
                    tot_loss_aux += cur_loss_aux.item()
            else:
                n_dummy += 1
                cur_loss = self._dummy_loss()
                if self.is_main and n_dummy <= 5:
                    logger.warning(
                        f"Non-finite L_se epoch {epoch} key={key[0]} "
                        f"n_spks={int(n_spks[0].item())} aux_ok={bool(aux_ok)} pres_ok={bool(pres_ok)}"
                    )

            if not torch.isfinite(cur_loss):
                cur_loss = self._dummy_loss()

            if self.distributed and self.rxs_balance not in ("batch", "ema"):
                packed = torch.tensor(
                    [self.rxs_loss_weight, 1.0 if self._rxs_autoscale_done else 0.0],
                    device=self.device,
                )
                torch.distributed.broadcast(packed, src=0)
                self.rxs_loss_weight = float(packed[0].item())
                self._rxs_autoscale_done = packed[1].item() >= 0.5

            cur_loss.backward()
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad.nan_to_num_(0.0)
            if self.config['engine']['clip_norm']:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config['engine']['clip_norm'])
            self.main_optimizer.step()
            torch.cuda.synchronize()
            n_batch += 1
            step_in_epoch = skip_batches + n_batch
            if n_batch == 1 and self.is_main:
                lse = cur_loss_main.item() if torch.isfinite(cur_loss_main) else float("nan")
                alloc, reserved = self._cuda_mem_gb()
                bare0 = util_dist.unwrap_model(self.model)
                pack0 = getattr(bare0, "last_recorr", None) or {}
                logger.info(
                    f"first train step ok: L_se={lse:.3f} "
                    f"L_rxs={float(cur_loss_rxs.detach().item()) if rxs_ok else float('nan'):.4f} "
                    f"rxs_cos={float(pack0.get('rxs_cos', float('nan'))):.3f} "
                    f"w_rxs={self.rxs_loss_weight:.3f} "
                    f"tf_p={getattr(bare0, '_teacher_force_prob', lambda: 0.0)():.3f} "
                    f"tf_used={int(bool(pack0.get('tf_used', False)))} "
                    f"plugin_used={int(bool(pack0.get('plugin_used', False)))} "
                    f"pass1_w={self.pass1_loss_weight:.2f} "
                    f"peak_alloc={alloc:.2f}GB peak_reserved={reserved:.2f}GB"
                )
                self._log_recorr_norms(f"epoch={epoch} step=1")
            is_last = n_batch >= len(dataloader)
            do_save = bool(save_every) and (step_in_epoch % save_every == 0)
            do_valid = bool(valid_every) and (step_in_epoch % valid_every == 0) and (not is_last)
            if do_save or do_valid:
                self._step_ckpt_and_eval(epoch, step_in_epoch, do_save=do_save, do_valid=do_valid)
            pbar.update(1)
            denom = max(n_finite, 1)
            pbar_dict = {'L_se': tot_loss/denom, 'L_se_aux': tot_loss_aux/denom,
                         'L_pres': tot_loss_pres/denom, 'pres_acc': tot_acc_pres/denom,
                         'L_rxs': tot_loss_rxs/max(n_rxs, 1), 'rxs_cos': tot_rxs_cos/max(n_rxs, 1),
                         'w_rxs': self.rxs_loss_weight}
            pbar.set_postfix(format_pbar(pbar_dict))
        pbar.close()
        if self.is_main:
            logger.info(
                f"epoch {epoch} train finite={n_finite}/{n_batch} "
                f"dummy={n_dummy} drop_aux={n_drop_aux}"
            )

        denom = max(n_finite, 1)
        dict_loss = {'L_se': tot_loss / denom}
        if self.use_SepRe:
            dict_loss['L_se_aux'] = tot_loss_aux / denom
        if estim_pres is not None:
            dict_loss['L_pres'] = tot_loss_pres / denom
            dict_loss['pres_acc'] = tot_acc_pres / denom
        if n_rxs:
            dict_loss['L_rxs'] = tot_loss_rxs / n_rxs
            dict_loss['rxs_cos'] = tot_rxs_cos / n_rxs
            dict_loss['w_rxs'] = self.rxs_loss_weight
        return dict_loss, n_batch

    def _log_recorr_norms(self, tag):
        bare = util_dist.unwrap_model(self.model)
        if not getattr(bare, "recorr_enabled", False):
            return
        keys = (
            "rxs_head_final.fc2.weight",
            "rxs_head_final.net.weight",
            "recorr_film_mod.film.weight",
            "recorr_gate.g_r.weight",
            "recorr_gate.g_r.bias",
            "recorr_gate.g_x.weight",
            "recorr_whead.fc2.weight",
            "recorr_whead.fc2.bias",
        )
        named = dict(bare.named_parameters())
        parts = []
        for key in keys:
            p = named.get(key)
            if p is None:
                continue
            parts.append(f"{key}={float(p.detach().float().norm()):.4e}")
        if parts:
            logger.info(f"[recorr-weights] {tag} " + " ".join(parts))

    def _selection_valid_kwargs(self):
        """Same N and seed for mid-epoch and end-of-epoch best-ckpt selection."""
        n = int(self.config["engine"].get("valid_num_samples", 0) or 0)
        if n <= 0:
            n = int(self.config["engine"].get("mid_valid_num_samples", 0) or 0)
        if n <= 0:
            n = int(self.subset_conf["valid"].get("num_per_epoch", 0) or 0)
        seed = self.config["engine"].get("valid_fixed_seed")
        return {
            "num_samples": (int(n) if n else None),
            "subset_seed": (None if seed is None else int(seed)),
        }

    def _step_ckpt_and_eval(self, epoch, step_in_epoch, do_save=True, do_valid=False):
        """Save latest (and maybe best) at a train-step boundary; optional mid-epoch valid."""
        torch.cuda.empty_cache()
        util_dist.barrier()
        if self.is_main:
            try:
                if do_save:
                    path = util_engine.save_latest_checkpoint(
                        epoch, self.model, self.main_optimizer, self.checkpoint_path,
                        step_in_epoch=step_in_epoch, is_epoch_end=False,
                        warmup_scheduler=self.warmup_scheduler,
                    )
                    alloc, reserved = self._cuda_mem_gb()
                    logger.info(
                        f"saved step ckpt epoch={epoch} step={step_in_epoch} -> {path} "
                        f"peak_alloc={alloc:.2f}GB peak_reserved={reserved:.2f}GB"
                    )
                if do_valid:
                    vkw = self._selection_valid_kwargs()
                    vd = {'L_se': float("nan")}
                    t0 = time.time()
                    for part, loader in self.dev_loaders.items():
                        vd, vn = self._validate(
                            loader, epoch, pbar_label="MID-VALID", **vkw)
                        logger.info(
                            format_epoch_log(
                                self.config_name, epoch, f"MID-VALID-{part.upper()}",
                                vd, time.time() - t0,
                                suffix=f" step={step_in_epoch} n={vn}",
                            )
                        )
                    is_best = util_engine.update_best_checkpoint(
                        epoch, self.model, self.main_optimizer, self.checkpoint_path,
                        val_metric=vd['L_se'], best_tracker=self.best_tracker,
                        step_in_epoch=step_in_epoch, is_epoch_end=False,
                        warmup_scheduler=self.warmup_scheduler,
                    )
                    if is_best:
                        util_engine.sync_checkpoint_to_home(
                            self.checkpoint_path, "SS", self.config_name)
                    self._log_recorr_norms(f"epoch={epoch} step={step_in_epoch}")
                    logger.info(
                        f"[mid-eval] epoch={epoch} step={step_in_epoch} "
                        f"L_se={vd.get('L_se'):.4f} L_rxs={vd.get('L_rxs', float('nan'))} "
                        f"rxs_cos={vd.get('rxs_cos', float('nan'))} n={vn} best={int(is_best)}"
                    )
            except Exception:
                logger.exception("step ckpt/eval failed; continuing training")
        util_dist.barrier()
        self.model.train()

    def _validate(self, _dataloader, epoch, is_test=False, save_dir=None,
                  num_samples=None, pbar_label=None, subset_seed=None):
        if is_test:
            dataloader = _dataloader
            pbar_desc, pbar_colour = 'TEST', 'WHITE'
        else:
            dataloader = util_engine.create_dataloader_with_sampler(
                _dataloader, self.subset_conf["valid"], self.loader_config,
                distributed=False, epoch=epoch, override_num_samples=num_samples,
                subset_seed=subset_seed)
            pbar_desc = pbar_label or 'VALID'
            pbar_colour = 'RED'

        cal_SDRi = is_test and self.config.get("eval_SDRi", False)
        # Unknown-N: presence head chooses K. Used for both valid and test so
        # checkpoint selection matches the inference protocol.
        test_unknown = self.config.get("test_unknown_n_spks", False)

        self.model.eval()
        tot_loss = tot_sisnri = tot_loss_pres = tot_loss_rxs = tot_rxs_cos = 0
        tot_acc_pres = n_batch = n_rxs = 0
        tot_sdr = tot_sdri = 0
        random_sample_idx = 10
        pbar = tqdm(total=len(dataloader), unit='batch', desc=pbar_desc, colour=pbar_colour,
                    dynamic_ncols=True, bar_format=PBAR_FMT, disable=not self.is_main)
        with torch.inference_mode():
            for batch in dataloader:
                key, mixture, target = batch['key'], batch['mixture'], batch['target']
                n_spks, presence = batch['n_spks'], batch['pres_label']
                # feature pre-processing
                feat = self._extractor(mixture, target, presence, n_spks)
                mixture_stft, target_stft, model_input = feat['mix_stft'], feat['target_stft'], feat['model_input']
                presence, n_spks = feat['presence'], feat['n_spks']
                # network forward
                n_spks_prior = None if test_unknown else n_spks
                estim_stft, _, estim_pres = self.model(model_input, n_spks=n_spks_prior)

                # adjust n_spks pair when unknown n_spks test
                if test_unknown:
                    if len(estim_stft) > len(target_stft):
                        estim_stft = estim_stft[:len(target_stft)]
                    elif len(estim_stft) < len(target_stft):
                        for i in range(len(estim_stft), len(target_stft)):
                            B, F, T = target_stft[i].shape
                            dtype = estim_stft[0].dtype if estim_stft else torch.float32
                            zeros_tensor = torch.ones(
                                B, F, T, 2, device=target_stft[i].device, dtype=dtype
                            ) * 1.0e-8
                            estim_stft.append(zeros_tensor)
                elif is_test:
                    assert len(estim_stft) == len(target_stft), "Estimated source number is different from target source number."

                # loss
                cur_loss_list = self.calculate_loss(estim_stft, target_stft, mixture_stft,
                                                    estim_pres=estim_pres, presence=presence, n_spks=n_spks, cal_SDRi=cal_SDRi)
                cur_loss_main, cur_loss_aux, cur_sisnri, cur_loss_pres, cur_acc, sdr_out, sdr_in, cur_loss_rxs = cur_loss_list
                tot_loss += cur_loss_main.item()
                if estim_pres is not None:
                    tot_loss_pres += cur_loss_pres.item()
                    tot_acc_pres += cur_acc.item()
                if cur_loss_rxs is not None and torch.isfinite(cur_loss_rxs):
                    tot_loss_rxs += cur_loss_rxs.item()
                    n_rxs += 1
                    pack = getattr(util_dist.unwrap_model(self.model), "last_recorr", None)
                    if pack and pack.get("rxs_cos") is not None:
                        tot_rxs_cos += float(pack["rxs_cos"])
                tot_sisnri += cur_sisnri.item()
                if sdr_out is not None:
                    tot_sdri += sdr_out - sdr_in
                    tot_sdr += sdr_out

                # save enhanced audio
                if save_dir is not None:
                    estim_stft_c = [torch.complex(e[...,0], e[...,1]) for e in estim_stft]
                    estim_wav = [self.istft(e.squeeze(1), cplx=True)[0].cpu().numpy() for e in estim_stft_c]
                    key_stem = Path(key[0]).stem
                    os.makedirs(save_dir, exist_ok=True)
                    for spk_idx, wav in enumerate(estim_wav):
                        out_path = os.path.join(save_dir, f"{key_stem}_spk{spk_idx}.wav")
                        sf.write(out_path, wav, self.fs)

                # TensorBoard sample logging (validation only)
                if not is_test and n_batch == random_sample_idx:
                    try:
                        self.logging_sample(estim_stft, target_stft, mixture, epoch, n_spks)
                    except Exception:
                        logger.exception("TensorBoard sample logging failed; continuing validation")

                # update the progress bar
                n_batch += 1
                pbar.update(1)
                pbar_dict = {'L_se': tot_loss/n_batch, 'SISNRi': tot_sisnri/n_batch,
                             'L_pres': tot_loss_pres/n_batch, 'pres_acc': tot_acc_pres/n_batch,
                             'L_rxs': (tot_loss_rxs / n_rxs) if n_rxs else float('nan'),
                             'rxs_cos': (tot_rxs_cos / n_rxs) if n_rxs else float('nan')}
                if cal_SDRi:
                    pbar_dict['SDR'] = tot_sdr/n_batch
                    pbar_dict['SDRi'] = tot_sdri/n_batch
                pbar.set_postfix(format_pbar(pbar_dict))
            pbar.close()

        dict_loss = {'L_se': tot_loss / n_batch, 'SISNRi': tot_sisnri / n_batch}
        if estim_pres is not None:
            dict_loss['L_pres'] = tot_loss_pres / n_batch
            dict_loss['pres_acc'] = tot_acc_pres / n_batch
        if n_rxs:
            dict_loss['L_rxs'] = tot_loss_rxs / n_rxs
            dict_loss['rxs_cos'] = tot_rxs_cos / n_rxs
        if sdr_out is not None:
            dict_loss['SDR'] = tot_sdr / n_batch
            dict_loss['SDRi'] = tot_sdri / n_batch
        return dict_loss, n_batch



    @logger_wraps()
    def run_eval(self):
        save_cfg = self.config["engine"].get("save_audio", {})
        if save_cfg.get("enabled", False):
            save_root = save_cfg.get("path", "log/eval_audio")
            if not os.path.isabs(save_root):
                save_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_root)
        else:
            save_root = None
        with torch.cuda.device(self.device):
            for part, loader in self.dev_loaders.items():
                save_dir = os.path.join(save_root, part) if save_root else None
                t0 = time.time()
                td, tn = self._validate(loader, self.start_epoch-1, is_test=True, save_dir=save_dir)
                t1 = time.time()
                logger.info(format_epoch_log(self.config_name, self.start_epoch-1, f"EVAL-{part.upper()}", td, t1-t0))
            if save_root:
                logger.info(f"Enhanced audio saved to {save_root}")
        logger.info(f"Evaluating done!")


    @logger_wraps()
    def run(self):
        with torch.cuda.device(self.device):
            start_time = time.time()
            logger.info(f"\n⚡⚡⚡⚡⚡⚡⚡⚡⚡ [CONFIG] {self.config_name} ⚡⚡⚡⚡⚡⚡⚡⚡⚡")
            if self.start_epoch > 10:
                for part, loader in self.dev_loaders.items():
                    t0 = time.time()
                    init_dict, init_n = self._validate(loader, self.start_epoch-1)
                    t1 = time.time()
                    logger.info(format_epoch_log(self.config_name, self.start_epoch-1, f"INIT-{part.upper()}", init_dict, t1-t0))

            for epoch in range(self.start_epoch, self.config['engine']['max_epoch']):

                # training
                train_start_time = time.time()
                train_dict, train_n_batch = self._train(self.train_loaders, epoch)
                train_end_time = time.time()
                torch.cuda.empty_cache()
                util_dist.barrier()

                if self.is_main:
                    logger.info(format_epoch_log(self.config_name, epoch, "TRAIN", train_dict, train_end_time - train_start_time))
                    # Save before validation: a TB/valid crash must not drop the epoch.
                    try:
                        util_engine.save_latest_checkpoint(
                            epoch, self.model, self.main_optimizer, self.checkpoint_path,
                            step_in_epoch=train_n_batch, is_epoch_end=True,
                            warmup_scheduler=self.warmup_scheduler,
                        )
                    except Exception:
                        logger.exception("pre-validation checkpoint save failed")

                # validation & test (rank 0 only — tiny smoke/valid sets)
                valid_results = {}
                vd = {'L_se': train_dict['L_se']}
                if self.is_main:
                    try:
                        vkw = self._selection_valid_kwargs()
                        for part, loader in self.dev_loaders.items():
                            t0 = time.time()
                            vd, vn = self._validate(loader, epoch, **vkw)
                            t1 = time.time()
                            torch.cuda.empty_cache()
                            logger.info(format_epoch_log(
                                self.config_name, epoch, part.upper(), vd, t1-t0,
                                suffix=f" n={vn}",
                            ))
                            valid_results[part] = vd
                    except Exception:
                        logger.exception("validation failed; train checkpoint already saved")

                    util_engine.step_scheduler(self.main_scheduler, epoch, self.config['engine']['start_scheduling'], val_loss=vd['L_se'])

                    try:
                        is_best = util_engine.save_checkpoint_optimized(
                            epoch, self.model, self.main_optimizer, self.checkpoint_path,
                            val_metric=vd['L_se'], best_tracker=self.best_tracker,
                            warmup_scheduler=self.warmup_scheduler)
                        util_engine.sync_checkpoint_to_home(self.checkpoint_path, "SS", self.config_name)
                    except Exception:
                        logger.exception("epoch checkpoint/export failed")
                        is_best = False

                    logger.info(f"[{self.config_name}][Epoch {epoch:3d}] LR={self.main_optimizer.param_groups[0]['lr']:.2e}")

                    try:
                        tb_metrics = {"Loss/train": train_dict['L_se']}
                        if 'L_rxs' in train_dict:
                            tb_metrics["Loss_rxs/train"] = train_dict['L_rxs']
                            tb_metrics["w_rxs"] = train_dict.get('w_rxs', self.rxs_loss_weight)
                            if 'rxs_cos' in train_dict:
                                tb_metrics["rxs_cos/train"] = train_dict['rxs_cos']
                        for part, vdp in valid_results.items():
                            tb_metrics[f"Loss/{part}"] = vdp['L_se']
                            tb_metrics[f"SISNRi/{part}"] = vdp['SISNRi']
                            if 'L_pres' in vdp:
                                tb_metrics[f"Loss_pres/{part}"] = vdp['L_pres']
                                tb_metrics[f"Pres_acc/{part}"] = vdp['pres_acc']
                            if 'L_rxs' in vdp:
                                tb_metrics[f"Loss_rxs/{part}"] = vdp['L_rxs']
                            if 'rxs_cos' in vdp:
                                tb_metrics[f"rxs_cos/{part}"] = vdp['rxs_cos']
                        tb_metrics["LR"] = self.main_optimizer.param_groups[0]['lr']
                        log_scalars_to_tb(self.writer, tb_metrics, epoch)
                        if self.writer is not None:
                            self.writer.flush()
                    except Exception:
                        logger.exception("TensorBoard epoch logging failed; continuing")
                else:
                    util_engine.step_scheduler(self.main_scheduler, epoch, self.config['engine']['start_scheduling'], val_loss=None)
                util_dist.barrier()

        logger.info(f"Training for {self.config['engine']['max_epoch']} epochs done!")
