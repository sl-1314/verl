# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automodel (nemo_automodel) engine for verl SFT training.

This engine delegates model building, parallelization, optimizer sharding,
LR scheduling, gradient clipping, and checkpointing to Automodel's
infrastructure while using verl's training loop, data pipeline, and loss function.
"""

import inspect
import logging
import math
import os
import time as _time
import re
import shutil
from contextlib import nullcontext
from typing import Any, Callable, Optional

import torch
import torch.distributed
from huggingface_hub.constants import HF_HUB_CACHE
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.checkpoint.utils import (
    clear_checkpoint_incomplete,
    is_checkpoint_incomplete,
    mark_checkpoint_incomplete,
)
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.components.training.utils import (
    prepare_for_final_backward,
    prepare_for_grad_accumulation,
    scale_grads_and_clip_grad_norm,
)
from tensordict import TensorDict
from torch.distributed.tensor import DTensor

import verl.utils.tensor.torch_functional as verl_F
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.distributed.determinism import enable_full_determinism
from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.tensor.torch_functional import logprobs_from_logits
from verl.workers.config import AutomodelEngineConfig, AutomodelOptimizerConfig, CheckpointConfig, HFModelConfig
from verl.workers.engine.checkpoint_manager import BaseCheckpointManager
from verl.workers.rollout.vllm.utils.engram import is_engram_table_param

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from .utils import (
    build_automodel_model,
    build_distributed_setup_from_engine_config,
    get_dp_group_size,
    get_dp_rank,
    get_pp_rank,
    get_tp_rank,
    load_automodel_model_to_gpu,
    load_automodel_optimizer,
    maybe_fully_shard_optimizer,
    offload_automodel_model_to_cpu,
    offload_automodel_optimizer,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _build_mtp_targets_and_mask(data: TensorDict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build packed global MTP targets (slot t -> token t+2) and boolean validity mask."""
    input_ids_nested = data["input_ids"]
    if not input_ids_nested.is_nested:
        raise NotImplementedError("AutomodelEngine MTP training expects jagged nested input_ids")
    cu_seqlens = input_ids_nested.offsets()
    total_nnz = int(cu_seqlens[-1].item())
    loss_mask = data["loss_mask"]

    if loss_mask.is_nested and loss_mask.values().shape[0] == total_nnz:
        target_mask = loss_mask.values().to(device=device, dtype=torch.bool)
    elif "responses" in data:
        responses = data["responses"]
        if responses.is_nested:
            resp_lens = responses.offsets().diff()
        else:
            prompts = data["prompts"]
            resp_lens = data["attention_mask"][:, prompts.shape[1] :].sum(dim=1)
        target_mask = torch.zeros(total_nnz, dtype=torch.bool, device=device)
        ends = cu_seqlens[1:].tolist()
        if loss_mask.is_nested:
            lm_offsets = loss_mask.offsets().tolist()
            lm_vals = loss_mask.values().to(device=device, dtype=torch.bool)
            for i, (end_i, rlen_t) in enumerate(zip(ends, resp_lens.tolist(), strict=True)):
                rlen = int(rlen_t)
                if rlen > 0:
                    lm_s = int(lm_offsets[i])
                    target_mask[int(end_i) - rlen : int(end_i)] = lm_vals[lm_s : lm_s + rlen]
        else:
            for i, (end_i, rlen_t) in enumerate(zip(ends, resp_lens.tolist(), strict=True)):
                rlen = int(rlen_t)
                if rlen > 0:
                    target_mask[int(end_i) - rlen : int(end_i)] = loss_mask[i, :rlen].to(
                        device=device, dtype=torch.bool
                    )
    else:
        target_mask = torch.zeros(total_nnz, dtype=torch.bool, device=device)
        starts = cu_seqlens[:-1].tolist()
        ends = cu_seqlens[1:].tolist()
        for i, (start_i, end_i) in enumerate(zip(starts, ends, strict=True)):
            slen = int(end_i) - int(start_i)
            if slen > 0:
                target_mask[int(start_i) : int(end_i)] = loss_mask[i, :slen].to(device=device, dtype=torch.bool)

    valid_boundary = torch.ones(total_nnz, dtype=torch.bool, device=device)
    for end_i in cu_seqlens[1:].tolist():
        end_idx = int(end_i)
        if end_idx >= 1:
            valid_boundary[end_idx - 1] = False
        if end_idx >= 2:
            valid_boundary[end_idx - 2] = False

    mtp_mask = torch.roll(target_mask, shifts=-2, dims=0) & valid_boundary
    mtp_labels = torch.roll(input_ids_nested.values().to(device=device), shifts=-2, dims=0)
    return mtp_labels, mtp_mask


class AutomodelEngine(BaseEngine):
    """Engine implementation using Automodel for distributed training."""

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: AutomodelEngineConfig,
        optimizer_config: AutomodelOptimizerConfig,
        checkpoint_config: CheckpointConfig,
        **kwargs,
    ):
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        model_mtp = getattr(self.model_config, "mtp", None)
        self.enable_mtp_train: bool = bool(
            model_mtp is not None
            and getattr(model_mtp, "enable", False)
            and getattr(model_mtp, "enable_train", False)
            and not getattr(self.engine_config, "forward_only", False)
        )
        self.mtp_detach_encoder: bool = (
            bool(getattr(model_mtp, "detach_encoder", False)) if self.enable_mtp_train else False
        )
        self.mtp_loss_scaling_factor: float = (
            float(getattr(model_mtp, "mtp_loss_scaling_factor", 0.1)) if self.enable_mtp_train else 0.0
        )
        self._mtp_loss_fn = None

        self.mode = None
        self.rank = torch.distributed.get_rank()

        # Apply compatibility patches early in the process
        from nemo_automodel._transformers.utils import apply_cache_compatibility_patches
        from nemo_automodel.shared.te_patches import apply_te_patches

        apply_cache_compatibility_patches()
        apply_te_patches()

        world_size = torch.distributed.get_world_size()
        self.distributed_setup = build_distributed_setup_from_engine_config(self.engine_config, world_size)
        self.distributed_config = self.distributed_setup.strategy_config
        self.device_mesh = self.distributed_setup.mesh_context.device_mesh
        self.moe_mesh = self.distributed_setup.mesh_context.moe_mesh
        self._saved_ckpt_paths: list[str] = []

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._router_replay_mode: str = getattr(getattr(self.engine_config, "router_replay", None), "mode", "disabled")
        self.enable_routing_replay: bool = self._router_replay_mode != "disabled" and not getattr(
            self.engine_config, "forward_only", False
        )

        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile
            else entropy_from_logits
        )

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def initialize(self):
        """Build the model, optimizer, LR scheduler, and checkpointer using Automodel infrastructure."""
        self.module = build_automodel_model(
            self.model_config,
            self.engine_config,
            self.distributed_config,
            self.device_mesh,
            self.moe_mesh,
            distributed_setup=self.distributed_setup,
        )
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if self.enable_mtp_train:
            if getattr(unwrapped, "mtp", None) is None or not hasattr(unwrapped, "lm_head"):
                raise NotImplementedError(
                    "model.mtp.enable_train=True requires a model with .mtp and .lm_head; "
                    f"got {type(unwrapped).__name__}"
                )
            from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy

            self._mtp_loss_fn = ChunkedCrossEntropy(chunk_len=2048, compile=False, ignore_index=-100, reduction="sum")
        elif getattr(unwrapped, "mtp", None) is not None:
            frozen_mtp_cnt = 0
            for pname, p in unwrapped.mtp.named_parameters():
                if p.requires_grad:
                    p.requires_grad_(False)
                    frozen_mtp_cnt += 1
            if frozen_mtp_cnt and self.rank == 0:
                logger.info(f"Froze {frozen_mtp_cnt} MTP parameter(s) (loaded for checkpoint preservation only).")
        sig = inspect.signature(unwrapped.forward)
        self._forward_params = set(sig.parameters.keys())
        self._forward_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        if getattr(self.engine_config, "freeze_ple_embeddings", True):
            frozen_ple_cnt = 0
            for pname, p in self.module.named_parameters():
                if is_engram_table_param(pname) and p.requires_grad:
                    p.requires_grad_(False)
                    frozen_ple_cnt += 1
            if frozen_ple_cnt and self.rank == 0:
                logger.info(f"Froze {frozen_ple_cnt} Engram/PLE lookup table parameter(s) for RL.")

        log_gpu_memory_usage("After Automodel model build", logger=logger)

        if self.enable_routing_replay:
            from nemo_automodel.components.moe.router_replay import RouterReplay

            n_rr = len(RouterReplay.instances())
            if n_rr == 0:
                raise RuntimeError(
                    f"router_replay.mode={self._router_replay_mode!r} enabled but no RouterReplay "
                    "instances were registered on model gates."
                )
            if self.rank == 0:
                logger.info(
                    "AutomodelEngine: router_replay enabled, mode=%s, gates=%d",
                    self._router_replay_mode,
                    n_rr,
                )

        if not self.engine_config.forward_only:
            self.optimizer = self._build_optimizer(self.module)
            # maybe shard optimizer for MegatronFSDP
            maybe_fully_shard_optimizer(self.module, self.optimizer, self.distributed_config)
            from nemo_automodel.components.moe.deep_gemm_fp8 import register_fp8_requant_hook

            register_fp8_requant_hook(self.module, self.optimizer)
            self.lr_scheduler = self._build_lr_scheduler(self.optimizer)
        else:
            self.optimizer = None
            self.lr_scheduler = None
        self._build_checkpointer()

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)
        torch.cuda.empty_cache()

    def _build_optimizer(self, module):
        """Build optimizer via Automodel's build_optimizer."""
        from nemo_automodel.components.optim.optimizer import build_optimizer as automodel_build_optimizer

        config = self.optimizer_config

        opt_target = f"{config.optimizer_impl}.{config.optimizer}"
        opt_dict = {
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "eps": config.eps,
            "betas": tuple(config.betas),
        }

        if config.master_weights:
            opt_dict["master_weights"] = config.master_weights
        if config.store_param_remainders:
            opt_dict["store_param_remainders"] = config.store_param_remainders

        _short_to_torch = {"bf16": "torch.bfloat16", "fp32": "torch.float32", "fp16": "torch.float16"}
        for attr in ("exp_avg_dtype", "exp_avg_sq_dtype", "master_weight_dtype"):
            val = getattr(config, attr, None)
            if val is not None:
                opt_dict[attr] = _short_to_torch.get(val, val)

        if config.override_optimizer_config:
            opt_dict.update(config.override_optimizer_config)

        optimizers = automodel_build_optimizer(module, (opt_target, opt_dict), device_mesh=self.device_mesh)
        assert len(optimizers) == 1, f"Expected 1 optimizer, got {len(optimizers)}"
        return optimizers[0]

    def _build_lr_scheduler(self, optimizer):
        cfg = self.optimizer_config
        total_steps = cfg.total_training_steps
        num_warmup_steps = cfg.lr_warmup_steps

        if num_warmup_steps <= 0:
            num_warmup_steps = int(cfg.lr_warmup_steps_ratio * total_steps)

        base_lr = cfg.lr
        init_lr_ratio = cfg.init_lr_ratio if cfg.init_lr_ratio is not None else 0.1
        min_lr_ratio = cfg.min_lr_ratio if cfg.min_lr_ratio is not None else 0.01

        if self.rank == 0:
            print(
                f"Automodel LR Scheduler: total_steps={total_steps}, warmup={num_warmup_steps}, "
                f"decay_style={cfg.lr_scheduler_type}, init_lr={base_lr * init_lr_ratio:.2e}, "
                f"max_lr={base_lr:.2e}, min_lr={base_lr * min_lr_ratio:.2e}"
            )

        scheduler = OptimizerParamScheduler(
            optimizer=optimizer,
            init_lr=base_lr * init_lr_ratio,
            max_lr=base_lr,
            min_lr=base_lr * min_lr_ratio,
            lr_warmup_steps=num_warmup_steps,
            lr_decay_steps=total_steps,
            lr_decay_style=cfg.lr_scheduler_type,
            start_wd=cfg.weight_decay,
            end_wd=cfg.weight_decay,
            wd_incr_steps=total_steps,
            wd_incr_style=getattr(cfg, "wd_incr_style", "constant"),
        )
        return scheduler

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())
        if self.enable_mtp_train and not forward_only:
            _, global_mtp_mask = _build_mtp_targets_and_mask(data, get_device_id())
            batch_mtp_num_tokens = global_mtp_mask.sum().to(device=get_device_id(), dtype=torch.int64)
            torch.distributed.all_reduce(
                batch_mtp_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
            tu.assign_non_tensor(data, batch_mtp_num_tokens=int(batch_mtp_num_tokens.item()))
        cp_size = self._get_cp_size()
        if cp_size > 1:
            tu.assign_non_tensor(data, sp_size=cp_size)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()

        if not forward_only:
            prepare_for_grad_accumulation([self.module])

            # Set MoE aux loss backward scale to counteract FSDP's gradient allreduce.
            if self.engine_config.ep_size > 1:
                from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

                MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(
                    float(get_dp_group_size(self.device_mesh, include_cp=True))
                )

        replay_active = bool(
            self.enable_routing_replay
            and tu.get_non_tensor_data(data=data, key="enable_routing_replay", default=False)
        )
        num_micro_batches = len(micro_batches)
        _prof = os.environ.get("QWEN4_PROFILE_TIMING", "0") == "1" and self.rank == 0 and not forward_only
        _t_fb0 = _time.perf_counter() if _prof else 0.0
        _t_fwd_sum = 0.0
        _t_bwd_sum = 0.0
        for i, micro_batch in enumerate(micro_batches):
            # Signal final backward for MoE
            if not forward_only and i == num_micro_batches - 1:
                prepare_for_final_backward([self.module])

            with ctx:
                try:
                    _tf0 = _time.perf_counter() if _prof else 0.0
                    loss, meta_info = self.forward_step(
                        micro_batch, loss_function=loss_function, forward_only=forward_only
                    )
                    _tf1 = _time.perf_counter() if _prof else 0.0
                    if not forward_only:
                        loss.backward()
                    _tf2 = _time.perf_counter() if _prof else 0.0
                    if _prof:
                        _t_fwd_sum += _tf1 - _tf0
                        _t_bwd_sum += _tf2 - _tf1
                finally:
                    if replay_active:
                        from nemo_automodel.components.moe.router_replay import RouterReplay

                        RouterReplay.set_mode(None)
                        RouterReplay.clear_indices()
            output_lst.append(meta_info)

        if _prof:
            print(
                f"[QWEN4_PROFILE_FWDBWD] micro_batches={num_micro_batches} total={_time.perf_counter() - _t_fb0:.3f}s | "
                f"fwd={_t_fwd_sum:.3f}s bwd={_t_bwd_sum:.3f}s",
                flush=True,
            )

        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def optimizer_step(self):
        _prof = os.environ.get("QWEN4_PROFILE_TIMING", "0") == "1" and self.rank == 0
        _t0 = _time.perf_counter() if _prof else 0.0
        grad_norm = scale_grads_and_clip_grad_norm(
            max_grad_norm=self.optimizer_config.clip_grad,
            model_parts=[self.module],
            norm_type=2.0,
            pp_enabled=False,
            device_mesh=self.device_mesh,
            moe_mesh=self.moe_mesh,
            ep_axis_name="ep" if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names else None,
            pp_axis_name=None,
            foreach=True,
            num_label_tokens=None,
            dp_group_size=get_dp_group_size(self.device_mesh, include_cp=True),
        )
        _t1 = _time.perf_counter() if _prof else 0.0

        if isinstance(grad_norm, torch.Tensor):
            grad_norm_val = grad_norm.item()
        else:
            grad_norm_val = float(grad_norm)

        # If grad_norm is not finite, skip the update
        if not torch.isfinite(torch.tensor(grad_norm_val)):
            print(f"WARN: grad_norm is not finite: {grad_norm_val}")
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
            if hasattr(self.module, "update_moe_gate_bias"):
                self.module.update_moe_gate_bias()
        if _prof:
            _t2 = _time.perf_counter()
            print(
                f"[QWEN4_PROFILE_OPTIM] clip_grad={_t1 - _t0:.3f}s | optim_step_requant={_t2 - _t1:.3f}s",
                flush=True,
            )

        return grad_norm_val

    def lr_scheduler_step(self):
        """Step Automodel's OptimizerParamScheduler and return current LR."""
        self.lr_scheduler.step(increment=1)
        lr = self.optimizer.param_groups[0]["lr"]
        return lr

    def get_data_parallel_rank(self):
        if self.device_mesh is not None:
            return self.device_mesh.get_local_rank("dp")
        return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        if self.device_mesh is not None:
            return self.device_mesh["dp"].size()
        return torch.distributed.get_world_size()

    def get_data_parallel_group(self):
        if self.device_mesh is not None:
            return self.device_mesh.get_group(mesh_dim="dp")
        return torch.distributed.group.WORLD

    def _get_cp_size(self) -> int:
        if self.device_mesh is not None and "cp" in self.device_mesh.mesh_dim_names:
            return int(self.device_mesh["cp"].size())
        return 1

    def _get_cp_mesh(self):
        if self._get_cp_size() > 1:
            return self.device_mesh["cp"]
        return None

    def _get_cp_group(self):
        cp_mesh = self._get_cp_mesh()
        return cp_mesh.get_group() if cp_mesh is not None else None

    def _owns_cp_attention(self) -> bool:
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        return bool(getattr(unwrapped, "_owns_cp_attention", False))

    def _get_cp_pad_multiple(self) -> int:
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        cfg = getattr(unwrapped, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        compress_ratios = getattr(text_cfg, "compress_ratios", None) or ()
        lcm = math.lcm(*(int(r) for r in compress_ratios if int(r) > 0), 1)
        qsa_ratio = int(getattr(text_cfg, "indexer_compress_ratio", 1) or 1)
        return max(lcm, qsa_ratio, 4)

    def is_mp_src_rank_with_outputs(self):
        is_collect = True
        if self.device_mesh is not None:
            if "tp" in self.device_mesh.mesh_dim_names and self.device_mesh["tp"].size() > 1:
                is_collect = is_collect and (self.device_mesh.get_local_rank("tp") == 0)
            if "cp" in self.device_mesh.mesh_dim_names and self.device_mesh["cp"].size() > 1:
                is_collect = is_collect and (self.device_mesh.get_local_rank("cp") == 0)
        return is_collect

    def train_mode(self, **kwargs):
        return AutomodelTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        return AutomodelEvalModeCtx(self, **kwargs)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if self.engine_config.forward_only:
            optimizer = False
            grad = False

        device_name = get_device_name()
        assert device in (device_name, "cpu")

        if device == device_name:
            if model:
                load_automodel_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_automodel_optimizer(self.optimizer, get_device_id())
        elif device == "cpu":
            if model:
                offload_automodel_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_automodel_optimizer(
                    self.optimizer,
                    empty_cache=model or os.environ.get("QWEN4_COLOCATE_CHAIN_OFFLOAD", "0") != "1",
                )
        else:
            raise ValueError(f"Invalid device type: {device}")

    def _build_checkpointer(self):
        save_contents = set(getattr(self.checkpoint_config, "save_contents", None) or ["model", "optimizer", "extra"])
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        is_peft = bool(hasattr(unwrapped, "peft_config")) or bool(
            getattr(self.checkpoint_config, "save_lora_only", False)
        )
        wants_hf_model = "hf_model" in save_contents
        ckpt_config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir="checkpoints/",
            model_save_format="safetensors" if (wants_hf_model or is_peft) else "torch_save",
            model_cache_dir=HF_HUB_CACHE,
            model_repo_id=self.model_config.path,
            save_consolidated=wants_hf_model,
            is_peft=is_peft,
        )
        self.checkpointer = Checkpointer(
            config=ckpt_config,
            dp_rank=get_dp_rank(self.device_mesh, include_cp=True),
            tp_rank=get_tp_rank(self.device_mesh),
            pp_rank=get_pp_rank(self.device_mesh),
            moe_mesh=self.moe_mesh,
        )

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """Save model, optimizer, LR scheduler, and per-rank RNG using Automodel's Checkpointer."""
        save_contents = set(getattr(self.checkpoint_config, "save_contents", None) or ["model", "optimizer", "extra"])
        os.makedirs(local_path, exist_ok=True)
        if self.rank == 0:
            mark_checkpoint_incomplete(local_path)
        torch.distributed.barrier()

        origin_module_device = next(self.module.parameters()).device.type
        if self._is_offload_param or origin_module_device == "cpu":
            load_automodel_model_to_gpu(self.module)
        if "optimizer" in save_contents and self._is_offload_optimizer and self.optimizer is not None:
            load_automodel_optimizer(self.optimizer, get_device_id())

        if "model" in save_contents or "hf_model" in save_contents:
            tokenizer = getattr(self.model_config, "tokenizer", None) if "hf_model" in save_contents else None
            self.checkpointer.save_model(self.module, local_path, tokenizer=tokenizer)

        if "optimizer" in save_contents and self.optimizer is not None:
            scheduler_list = [self.lr_scheduler] if self.lr_scheduler is not None else None
            self.checkpointer.save_optimizer(self.optimizer, self.module, local_path, scheduler=scheduler_list)

        if "extra" in save_contents:
            rng_state = BaseCheckpointManager.get_rng_state()
            torch.save(rng_state, os.path.join(local_path, f"rng_rank_{self.rank}.pt"))

        torch.distributed.barrier()
        if self.rank == 0:
            clear_checkpoint_incomplete(local_path)
            self._saved_ckpt_paths.append(local_path)
            if max_ckpt_to_keep and isinstance(max_ckpt_to_keep, int) and max_ckpt_to_keep > 0:
                while len(self._saved_ckpt_paths) > max_ckpt_to_keep:
                    obsolete = self._saved_ckpt_paths.pop(0)
                    if os.path.abspath(obsolete) != os.path.abspath(local_path):
                        shutil.rmtree(obsolete, ignore_errors=True)
        torch.distributed.barrier()

        if self._is_offload_param:
            offload_automodel_model_to_cpu(self.module)
        if self._is_offload_optimizer and self.optimizer is not None:
            offload_automodel_optimizer(self.optimizer)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """Load model, optimizer, LR scheduler, and per-rank RNG using Automodel's Checkpointer."""
        if is_checkpoint_incomplete(local_path):
            raise RuntimeError(f"Refusing to load incomplete Automodel checkpoint at {local_path}")
        load_contents = set(getattr(self.checkpoint_config, "load_contents", None) or ["model", "optimizer", "extra"])

        if self._is_offload_param:
            load_automodel_model_to_gpu(self.module)

        if "model" in load_contents or "hf_model" in load_contents:
            model_path = os.path.join(local_path, "model")
            if not os.path.isdir(model_path):
                model_path = local_path
            self.checkpointer.load_model(self.module, model_path)

        if "optimizer" in load_contents and self.optimizer is not None:
            scheduler_list = [self.lr_scheduler] if self.lr_scheduler is not None else None
            self.checkpointer.load_optimizer(self.optimizer, self.module, local_path, scheduler=scheduler_list)

        if "extra" in load_contents:
            rng_path = os.path.join(local_path, f"rng_rank_{self.rank}.pt")
            if os.path.exists(rng_path):
                rng_state = torch.load(rng_path, weights_only=False)
                BaseCheckpointManager.load_rng_state(rng_state)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_automodel_model_to_cpu(self.module)

        if self._is_offload_optimizer and self.optimizer is not None:
            offload_automodel_optimizer(self.optimizer)

    def get_per_tensor_param(self, **kwargs):
        if self._is_offload_param:
            load_automodel_model_to_gpu(self.module)
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        peft_config = None
        if hasattr(unwrapped, "peft_config") and not self.model_config.lora.get("merge", False):
            raw_peft = unwrapped.peft_config
            peft_config = raw_peft.get("default", None) if isinstance(raw_peft, dict) else raw_peft

        params = self.module.state_dict()
        adapter = getattr(unwrapped, "state_dict_adapter", None)
        fast_refit = os.environ.get("QWEN4_FAST_REFIT", "0") == "1"
        infer_tp_info = kwargs.get("infer_tp_info")

        if adapter is not None and peft_config is None:
            fp8_native = bool(getattr(adapter, "fp8_native", False))
            frozen_names = {
                pname.replace("_checkpoint_wrapped_module.", "")
                for pname, p in self.module.named_parameters()
                if not p.requires_grad and not (fp8_native and pname.endswith(("_fp8", "_scale_inv")))
            }
            freeze_ple = bool(getattr(self.engine_config, "freeze_ple_embeddings", True))

            def param_generator():
                _ep_tp_cache: dict[int, tuple] = {}
                try:
                    for name, param in params.items():
                        clean_name = name.replace("_checkpoint_wrapped_module.", "")
                        if clean_name in frozen_names:
                            continue
                        if freeze_ple and is_engram_table_param(clean_name):
                            continue
                        if not self.enable_mtp_train and clean_name.startswith("mtp."):
                            continue
                        if fp8_native and clean_name.endswith((".gate_and_up_projs", ".down_projs")):
                            continue
                        if (
                            fp8_native
                            and isinstance(param, DTensor)
                            and "ep" in param.device_mesh.mesh_dim_names
                            and clean_name.endswith(
                                (
                                    ".gate_and_up_projs_fp8",
                                    ".gate_and_up_projs_scale_inv",
                                    ".down_projs_fp8",
                                    ".down_projs_scale_inv",
                                )
                            )
                            and hasattr(adapter, "moe_config")
                        ):
                            from nemo_automodel.components.moe.state_dict_utils import get_expert_slice_for_rank

                            mesh = param.device_mesh
                            n_experts = adapter.moe_config.n_routed_experts
                            local_tensor, _, _ = get_expert_slice_for_rank(param, n_experts)
                            ep_group = mesh.get_group("ep")
                            ep_rank = mesh.get_local_rank("ep")
                            ep_size = mesh["ep"].size()
                            experts_per_rank = n_experts // ep_size
                            remainder = n_experts % ep_size
                            expert_prefix = clean_name.rsplit(".", 1)[0]
                            inter_dim = adapter.moe_config.moe_inter_dim
                            is_gate_up = ".gate_and_up_projs_" in clean_name
                            is_scale = clean_name.endswith("_scale_inv")

                            if fast_refit and infer_tp_info is not None:
                                cache_key = id(ep_group)
                                if cache_key not in _ep_tp_cache:
                                    tp_size = int(infer_tp_info["size"])
                                    tp_rank = int(infer_tp_info["rank"])
                                    tp_ranks = list(infer_tp_info["ranks"])
                                    ep_ranks = torch.distributed.get_process_group_ranks(ep_group)
                                    aligned = (
                                        n_experts % ep_size == 0
                                        and inter_dim % tp_size == 0
                                        and ep_size % tp_size == 0
                                        and set(tp_ranks).issubset(set(ep_ranks))
                                    )
                                    peer_tp_ranks_t = None
                                    if aligned:
                                        local_tp_t = torch.tensor([tp_rank], dtype=torch.int64, device=local_tensor.device)
                                        gathered_tp = [torch.empty_like(local_tp_t) for _ in range(ep_size)]
                                        torch.distributed.all_gather(gathered_tp, local_tp_t, group=ep_group)
                                        peer_tp_list = [int(x.item()) for x in gathered_tp]
                                        expected_cnt = ep_size // tp_size
                                        counts_ok = all(peer_tp_list.count(r) == expected_cnt for r in range(tp_size))
                                        if counts_ok:
                                            if peer_tp_list != list(range(ep_size)):
                                                peer_tp_ranks_t = torch.tensor(
                                                    peer_tp_list, dtype=torch.int64, device=local_tensor.device
                                                )
                                        else:
                                            aligned = False
                                    _ep_tp_cache[cache_key] = (aligned, tp_size, tp_rank, peer_tp_ranks_t)

                                aligned, tp_size, tp_rank, peer_tp_ranks_t = _ep_tp_cache[cache_key]
                                if aligned:
                                    n_local = experts_per_rank
                                    shard = inter_dim // tp_size
                                    if is_gate_up and not is_scale:
                                        # [n_local, 2*inter, hidden] -> [tp_size, n_local, 2, shard, hidden]
                                        hidden = local_tensor.shape[2]
                                        sharded_u8 = (
                                            local_tensor.view(torch.uint8)
                                            .view(n_local, 2, tp_size, shard, hidden)
                                            .permute(2, 0, 1, 3, 4)
                                            .contiguous()
                                        )
                                        if peer_tp_ranks_t is not None:
                                            send_u8 = torch.index_select(sharded_u8, 0, peer_tp_ranks_t).reshape(
                                                ep_size, n_local, 2 * shard, hidden
                                            )
                                        else:
                                            send_u8 = sharded_u8.reshape(ep_size, n_local, 2 * shard, hidden)
                                        del sharded_u8
                                        recv_buf = torch.empty(
                                            send_u8.shape, dtype=local_tensor.dtype, device=local_tensor.device
                                        )
                                        torch.distributed.all_to_all_single(
                                            recv_buf.view(torch.uint8), send_u8, group=ep_group
                                        )
                                        del send_u8
                                        yield (
                                            f"__fast_moe_preshard__:{expert_prefix}.w13_weight",
                                            recv_buf.view(n_experts, 2 * shard, hidden),
                                        )
                                        continue
                                    elif not is_gate_up and not is_scale:
                                        # [n_local, hidden, inter] -> [tp_size, n_local, hidden, shard]
                                        hidden = local_tensor.shape[1]
                                        sharded_u8 = (
                                            local_tensor.view(torch.uint8)
                                            .view(n_local, hidden, tp_size, shard)
                                            .permute(2, 0, 1, 3)
                                            .contiguous()
                                        )
                                        if peer_tp_ranks_t is not None:
                                            send_u8 = torch.index_select(sharded_u8, 0, peer_tp_ranks_t)
                                        else:
                                            send_u8 = sharded_u8
                                        del sharded_u8
                                        recv_buf = torch.empty(
                                            send_u8.shape, dtype=local_tensor.dtype, device=local_tensor.device
                                        )
                                        torch.distributed.all_to_all_single(
                                            recv_buf.view(torch.uint8), send_u8, group=ep_group
                                        )
                                        del send_u8
                                        yield (
                                            f"__fast_moe_preshard__:{expert_prefix}.w2_weight",
                                            recv_buf.view(n_experts, hidden, shard),
                                        )
                                        continue
                                    elif is_gate_up and is_scale:
                                        all_s = torch.empty(
                                            (ep_size, n_local, *local_tensor.shape[1:]),
                                            dtype=local_tensor.dtype,
                                            device=local_tensor.device,
                                        )
                                        torch.distributed.all_gather_into_tensor(
                                            all_s, local_tensor.contiguous(), group=ep_group
                                        )
                                        all_s = all_s.view(n_experts, *local_tensor.shape[1:])
                                        inter_blocks = local_tensor.shape[1] // 2
                                        if inter_blocks >= tp_size:
                                            s_shard = inter_blocks // tp_size
                                            s_off = tp_rank * s_shard
                                            g_s = all_s[:, s_off : s_off + s_shard, :]
                                            u_s = all_s[:, inter_blocks + s_off : inter_blocks + s_off + s_shard, :]
                                        else:
                                            s_idx = (tp_rank * inter_blocks) // tp_size
                                            g_s = all_s[:, s_idx : s_idx + 1, :]
                                            u_s = all_s[:, inter_blocks + s_idx : inter_blocks + s_idx + 1, :]
                                        out_s = torch.cat([g_s, u_s], dim=1).contiguous()
                                        del all_s
                                        yield f"__fast_moe_preshard__:{expert_prefix}.w13_weight_scale_inv", out_s
                                        continue
                                    else:
                                        all_s = torch.empty(
                                            (ep_size, n_local, *local_tensor.shape[1:]),
                                            dtype=local_tensor.dtype,
                                            device=local_tensor.device,
                                        )
                                        torch.distributed.all_gather_into_tensor(
                                            all_s, local_tensor.contiguous(), group=ep_group
                                        )
                                        all_s = all_s.view(n_experts, *local_tensor.shape[1:])
                                        inter_blocks = local_tensor.shape[2]
                                        if inter_blocks >= tp_size:
                                            s_shard = inter_blocks // tp_size
                                            s_off = tp_rank * s_shard
                                            out_s = all_s[:, :, s_off : s_off + s_shard].contiguous()
                                        else:
                                            s_idx = (tp_rank * inter_blocks) // tp_size
                                            out_s = all_s[:, :, s_idx : s_idx + 1].contiguous()
                                        del all_s
                                        yield f"__fast_moe_preshard__:{expert_prefix}.w2_weight_scale_inv", out_s
                                        continue

                            if fast_refit:
                                tp_size = int(infer_tp_info["size"]) if infer_tp_info is not None else 0
                                tp_rank = int(infer_tp_info["rank"]) if infer_tp_info is not None else 0
                                kind = (
                                    ("w13_s" if is_scale else "w13_w")
                                    if is_gate_up
                                    else ("w2_s" if is_scale else "w2_w")
                                )
                                for src_ep_rank in range(ep_size):
                                    if src_ep_rank < remainder:
                                        n_src = experts_per_rank + 1
                                        s_exp = src_ep_rank * n_src
                                    else:
                                        n_src = experts_per_rank
                                        s_exp = (
                                            remainder * (experts_per_rank + 1)
                                            + (src_ep_rank - remainder) * experts_per_rank
                                        )
                                    if n_src == 0:
                                        continue
                                    buf = (
                                        local_tensor.contiguous()
                                        if src_ep_rank == ep_rank
                                        else torch.empty(
                                            (n_src, *local_tensor.shape[1:]),
                                            dtype=local_tensor.dtype,
                                            device=local_tensor.device,
                                        )
                                    )
                                    comm_buf = buf.view(torch.uint8) if buf.dtype == torch.float8_e4m3fn else buf
                                    torch.distributed.broadcast(comm_buf, group_src=src_ep_rank, group=ep_group)
                                    yield (
                                        f"__fast_moe_chunk__:{s_exp}:{s_exp + n_src}:{kind}:{tp_size}:{tp_rank}:{expert_prefix}",
                                        buf,
                                    )
                                continue

                            hf_suffix = "weight_scale_inv" if is_scale else "weight"
                            split_dim = (inter_dim + 127) // 128 if is_scale else inter_dim
                            is_fp8_dtype = local_tensor.dtype == torch.float8_e4m3fn

                            for src_ep_rank in range(ep_size):
                                if src_ep_rank < remainder:
                                    n_src = experts_per_rank + 1
                                    s_exp = src_ep_rank * n_src
                                else:
                                    n_src = experts_per_rank
                                    s_exp = (
                                        remainder * (experts_per_rank + 1)
                                        + (src_ep_rank - remainder) * experts_per_rank
                                    )
                                if n_src == 0:
                                    continue
                                buf = (
                                    local_tensor.contiguous()
                                    if src_ep_rank == ep_rank
                                    else torch.empty(
                                        (n_src, *local_tensor.shape[1:]),
                                        dtype=local_tensor.dtype,
                                        device=local_tensor.device,
                                    )
                                )
                                comm_buf = buf.view(torch.uint8) if is_fp8_dtype else buf
                                torch.distributed.broadcast(comm_buf, group_src=src_ep_rank, group=ep_group)
                                for i in range(n_src):
                                    eid = s_exp + i
                                    t = buf[i]
                                    if is_gate_up:
                                        yield f"{expert_prefix}.{eid}.gate_proj.{hf_suffix}", t[:split_dim].contiguous()
                                        yield f"{expert_prefix}.{eid}.up_proj.{hf_suffix}", t[split_dim:].contiguous()
                                    else:
                                        yield f"{expert_prefix}.{eid}.down_proj.{hf_suffix}", t.contiguous()
                                del buf
                        elif (
                            isinstance(param, DTensor)
                            and "ep" in param.device_mesh.mesh_dim_names
                            and clean_name.endswith((".gate_and_up_projs", ".down_projs"))
                            and hasattr(adapter, "moe_config")
                            and hasattr(adapter, "_expert_path_segment")
                        ):
                            from nemo_automodel.components.moe.state_dict_utils import get_expert_slice_for_rank
                            from torch.distributed.tensor import Replicate, Shard

                            mesh = param.device_mesh
                            ep_dim = mesh.mesh_dim_names.index("ep")
                            if any(
                                i != ep_dim and isinstance(pl, Shard) and mesh.size(i) > 1
                                for i, pl in enumerate(param.placements)
                            ):
                                target_placements = [
                                    Shard(0) if i == ep_dim else Replicate()
                                    for i in range(len(param.placements))
                                ]
                                param = param.redistribute(mesh, target_placements)

                            n_experts = adapter.moe_config.n_routed_experts
                            local_tensor, _, _ = get_expert_slice_for_rank(param, n_experts)
                            ep_group = mesh.get_group("ep")
                            ep_rank = mesh.get_local_rank("ep")
                            ep_size = mesh["ep"].size()
                            experts_per_rank = n_experts // ep_size
                            remainder = n_experts % ep_size
                            layer_num = re.search(r"layers\.(\d+)", clean_name).group(1)
                            hf_prefix = (
                                "mtp."
                                if clean_name.startswith("mtp.")
                                else getattr(adapter, "_hf_prefix", "model.")
                            )
                            expert_seg = getattr(adapter, "_expert_path_segment", "ffn.experts")
                            inter_dim = adapter.moe_config.moe_inter_dim
                            is_gate_up = clean_name.endswith(".gate_and_up_projs")
                            is_gated = getattr(adapter, "_is_gated_moe", True)

                            for src_ep_rank in range(ep_size):
                                if src_ep_rank < remainder:
                                    n_src = experts_per_rank + 1
                                    s_exp = src_ep_rank * n_src
                                else:
                                    n_src = experts_per_rank
                                    s_exp = (
                                        remainder * (experts_per_rank + 1)
                                        + (src_ep_rank - remainder) * experts_per_rank
                                    )
                                if n_src == 0:
                                    continue
                                buf = (
                                    local_tensor.contiguous()
                                    if src_ep_rank == ep_rank
                                    else torch.empty(
                                        (n_src, *local_tensor.shape[1:]),
                                        dtype=local_tensor.dtype,
                                        device=local_tensor.device,
                                    )
                                )
                                torch.distributed.broadcast(buf, group_src=src_ep_rank, group=ep_group)
                                for i in range(n_src):
                                    eid = s_exp + i
                                    w = buf[i]
                                    if is_gate_up:
                                        if is_gated:
                                            w_gate = w[:, :inter_dim].transpose(0, 1).contiguous()
                                            w_up = w[:, inter_dim:].transpose(0, 1).contiguous()
                                            for k_out, t_out in adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.gate_proj.weight",
                                                w_gate,
                                                quantization=False,
                                            ):
                                                yield k_out, t_out.contiguous()
                                            for k_out, t_out in adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.up_proj.weight",
                                                w_up,
                                                quantization=False,
                                            ):
                                                yield k_out, t_out.contiguous()
                                        else:
                                            w_up = w.transpose(0, 1).contiguous()
                                            for k_out, t_out in adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.up_proj.weight",
                                                w_up,
                                                quantization=False,
                                            ):
                                                yield k_out, t_out.contiguous()
                                    else:
                                        w_down = w.transpose(0, 1).contiguous()
                                        for k_out, t_out in adapter.convert_single_tensor_to_hf(
                                            f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.down_proj.weight",
                                            w_down,
                                            quantization=False,
                                        ):
                                            yield k_out, t_out.contiguous()
                                del buf
                        else:
                            unsharded_tensor = param.full_tensor() if isinstance(param, DTensor) else param
                            for k_out, t_out in adapter.convert_single_tensor_to_hf(
                                clean_name, unsharded_tensor.contiguous(), quantization=False
                            ):
                                yield k_out, t_out.contiguous()
                finally:
                    if self._is_offload_param:
                        offload_automodel_model_to_cpu(self.module)

            return param_generator(), peft_config

        params = convert_weight_keys(params, unwrapped)

        if self._is_offload_param:
            offload_automodel_model_to_cpu(self.module)

        def param_generator():
            for name, param in params.items():
                unsharded_tensor = param.full_tensor() if isinstance(param, DTensor) else param
                yield name, unsharded_tensor.contiguous()

        return param_generator(), peft_config


class AutomodelEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: AutomodelEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, AutomodelEngine)
        super().__enter__()
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, AutomodelEngine)
        # Reshard the root FSDP module
        if hasattr(self.engine.module, "reshard"):
            self.engine.module.reshard()
        super().__exit__(exc_type, exc_value, traceback)


class AutomodelTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: AutomodelEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, AutomodelEngine)
        super().__enter__()
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, AutomodelEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend=["automodel"], device=["cuda"])
class AutomodelEngineWithLMHead(AutomodelEngine):
    """Automodel engine for language model with LM head training."""

    def prepare_model_inputs(self, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        temperature = micro_batch["temperature"]
        temperature_item = temperature
        temperature_is_one = not isinstance(temperature, torch.Tensor) and float(temperature) == 1.0
        if use_fused_kernels:
            assert not isinstance(temperature, torch.Tensor), (
                "use_fused_kernels does not support per sample temperature yet"
            )
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        multi_modal_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]

        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]

        cp_mesh = self._get_cp_mesh()
        cp_enabled = cp_mesh is not None
        owns_cp = self._owns_cp_attention()
        output_args = {"temperature_is_one": temperature_is_one}

        if use_remove_padding:
            temperature_rmpad = verl_F.expand_as_nested(temperature, input_ids).values()
            temperature_rmpad = temperature_rmpad.unsqueeze(0)

            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids_rmpad = input_ids.values().unsqueeze(0)
                if position_ids.dim() == 3:
                    position_ids_rmpad = position_ids.values().unsqueeze(1)
                else:
                    position_ids_rmpad = position_ids.values().unsqueeze(0)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)
            temperature_rmpad = temperature_rmpad.squeeze(0)
            output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
            output_args["temperature_rmpad"] = temperature_rmpad

            model_inputs = {
                "input_ids": input_ids_rmpad,
                "attention_mask": None,
                "position_ids": position_ids_rmpad,
            }

            if self.engine_config.attn_implementation == "te":
                cu_seqlens = input_ids.offsets().to(torch.int32)
                max_seqlen = cu_seqlens.diff().max().item()
                model_inputs["qkv_format"] = "thd"
                model_inputs["cu_seqlens"] = cu_seqlens.unsqueeze(0)
                model_inputs["max_seqlen"] = max_seqlen
            elif owns_cp:
                model_inputs["cu_seqlens"] = input_ids.offsets().to(torch.long)

        else:
            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids = micro_batch["input_ids"]
                position_ids = micro_batch["position_ids"]
                loss_mask = micro_batch["loss_mask"]

                pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
                batch_size = micro_batch.batch_size[0]
                seq_len_effective = input_ids.offsets().diff()
                max_seq_len = max(seq_len_effective)

                input_ids_rmpad_rolled = torch.roll(input_ids.values(), shifts=-1, dims=0)
                output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
                output_args["temperature"] = temperature

                input_ids_padded = torch.nested.to_padded_tensor(
                    input_ids, padding=pad_token_id, output_size=(batch_size, max_seq_len)
                )

                if position_ids.dim() == 3:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, 4, max_seq_len)
                    ).transpose(0, 1)
                else:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, max_seq_len)
                    )

                attention_mask_list = [torch.ones_like(t, dtype=torch.int32) for t in loss_mask]
                attention_mask = torch.nested.as_nested_tensor(attention_mask_list, layout=torch.jagged)
                attention_mask = torch.nested.to_padded_tensor(
                    attention_mask, padding=0, output_size=(batch_size, max_seq_len)
                )

                model_inputs = {
                    "input_ids": input_ids_padded,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }

            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        extra_args = {}
        if use_fused_kernels and getattr(self.engine_config, "force_hf", False):
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True

        model_inputs.update(multi_modal_inputs)
        model_inputs.update(extra_args)

        if cp_enabled:
            if not owns_cp:
                raise NotImplementedError(
                    "AutomodelEngineWithLMHead CP currently supports models with _owns_cp_attention=True (e.g. Qwen4)"
                )
            from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
                shard_batch_for_qwen3_8_flash_next_cp,
            )

            tp_mesh = (
                self.device_mesh["tp"]
                if (
                    self.device_mesh is not None
                    and "tp" in self.device_mesh.mesh_dim_names
                    and self.device_mesh["tp"].size() > 1
                )
                else None
            )
            pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
            _, sharded_batch, layout = shard_batch_for_qwen3_8_flash_next_cp(
                cp_mesh=cp_mesh,
                tp_mesh=tp_mesh,
                batch=model_inputs,
                loss_mask=torch.zeros_like(model_inputs["input_ids"]),
                padding_token_id=int(pad_token_id),
                pad_multiple=self._get_cp_pad_multiple(),
            )
            sharded_batch.pop("labels", None)
            model_inputs = sharded_batch
            output_args["cp_context"] = model_inputs["_qwen3_8_flash_next_cp_context"]
            output_args["cp_layout"] = layout

        self._prepare_router_replay_inputs(micro_batch, output_args)

        return model_inputs, output_args

    def _prepare_router_replay_inputs(self, micro_batch: TensorDict, output_args: dict) -> None:
        if not self.enable_routing_replay:
            return
        if not tu.get_non_tensor_data(data=micro_batch, key="enable_routing_replay", default=False):
            return

        from nemo_automodel.components.moe.router_replay import RouterReplay, RouterReplayMode

        forward_only = bool(getattr(self, "_current_forward_only", False))
        if self._router_replay_mode == "R2" and forward_only:
            RouterReplay.clear_indices()
            RouterReplay.set_mode(RouterReplayMode.RECORD)
            return

        routed = micro_batch.get("routed_experts", None)
        if routed is None:
            raise RuntimeError(
                "router_replay REPLAY: micro_batch missing 'routed_experts'. "
                "Verify that rollout.enable_rollout_routing_replay=true (R3) or compute_log_prob (R2) "
                "attached routed_experts to the batch."
            )

        targets = (routed.values() if routed.is_nested else routed.reshape(-1, routed.shape[-2], routed.shape[-1])).to(
            dtype=torch.int64
        )
        cp_context = output_args.get("cp_context", None)
        if cp_context is not None:
            pad_len = cp_context.global_sequence_length - targets.shape[0]
            if pad_len > 0:
                targets = torch.nn.functional.pad(targets, (0, 0, 0, 0, 0, pad_len), value=0)
            targets = targets[cp_context.local_sequence_start : cp_context.local_sequence_end]

        topk = targets.shape[-1]
        if topk > 1:
            dup_mask = (targets == targets[..., :1]).all(dim=-1)
            if dup_mask.any():
                fallback = torch.arange(topk, device=targets.device, dtype=targets.dtype)
                targets = torch.where(dup_mask.unsqueeze(-1), fallback, targets)

        RouterReplay.set_replay_indices(list(targets.unbind(dim=1)))
        RouterReplay.set_mode(RouterReplayMode.REPLAY)

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        cp_context = output_args.get("cp_context", None)
        cp_layout = output_args.get("cp_layout", None)

        if isinstance(output, torch.Tensor):
            from types import SimpleNamespace

            output = SimpleNamespace(logits=output)

        has_fused_log_probs = bool(use_fused_kernels and hasattr(output, "log_probs"))

        model_output = {}
        input_ids = micro_batch["input_ids"]

        if use_remove_padding:
            input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
            temperature_rmpad = output_args["temperature_rmpad"]

            if cp_context is not None:
                padded_len = cp_context.global_sequence_length
                pad_len = padded_len - input_ids_rmpad_rolled.shape[0]
                if pad_len > 0:
                    input_ids_rmpad_rolled = torch.nn.functional.pad(input_ids_rmpad_rolled, (0, pad_len), value=0)
                    temperature_rmpad = torch.nn.functional.pad(temperature_rmpad, (0, pad_len), value=1.0)
                start = cp_context.local_sequence_start
                end = cp_context.local_sequence_end
                input_ids_rmpad_rolled = input_ids_rmpad_rolled[start:end]
                temperature_rmpad = temperature_rmpad[start:end]

            if has_fused_log_probs:
                log_probs = output.log_probs.squeeze(0)
                entropy_rmpad = output.entropy.squeeze(0)
            else:
                logits_rmpad = output.logits.squeeze(0)
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits_rmpad, DTensor):
                    logits_rmpad = logits_rmpad.full_tensor()
                if not output_args.get("temperature_is_one", False):
                    logits_rmpad = logits_rmpad / temperature_rmpad.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype)

                inplace_backward = True
                if calculate_entropy:
                    inplace_backward = False
                log_probs = logprobs_from_logits(
                    logits=logits_rmpad,
                    labels=input_ids_rmpad_rolled,
                    inplace_backward=inplace_backward,
                )

                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        if self.engine_config.entropy_from_logits_with_chunking:
                            entropy_rmpad = self.compute_entropy_from_logits(
                                logits_rmpad,
                                chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                            )
                        else:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)
                    else:
                        entropy_rmpad = torch.utils.checkpoint.checkpoint(
                            self.compute_entropy_from_logits, logits_rmpad
                        )

            if cp_context is not None:
                from nemo_automodel.components.models.qwen3_8_flash_next.cp import qwen3_8_flash_next_cp_all_gather

                differentiable = torch.is_grad_enabled()
                log_probs = qwen3_8_flash_next_cp_all_gather(
                    log_probs.unsqueeze(0),
                    cp_context,
                    sequence_dim=1,
                    differentiable=differentiable,
                ).squeeze(0)[: cp_layout.original_seq_len]
                if calculate_entropy:
                    entropy_rmpad = qwen3_8_flash_next_cp_all_gather(
                        entropy_rmpad.unsqueeze(0),
                        cp_context,
                        sequence_dim=1,
                        differentiable=differentiable,
                    ).squeeze(0)[: cp_layout.original_seq_len]

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                if calculate_entropy:
                    entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:
            response_length = tu.get_non_tensor_data(data=micro_batch, key="max_response_length", default=1024)
            if has_fused_log_probs:
                log_probs = output.log_probs[:, -response_length - 1 : -1]
                entropy = output.entropy[:, -response_length - 1 : -1]
            else:
                logits = output.logits
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits, DTensor):
                    logits = logits.full_tensor()
                if not output_args.get("temperature_is_one", False):
                    temperature = output_args["temperature"]
                    temperature = temperature.unsqueeze(-1).unsqueeze(-1)
                    logits = logits / temperature.clamp(min=1e-8).to(logits.dtype)

                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        entropy = verl_F.entropy_from_logits(logits)
                    else:
                        entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

                if pad_mode == DatasetPadMode.NO_PADDING:
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                    input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]

                    if cp_context is not None:
                        from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
                            qwen3_8_flash_next_cp_all_gather,
                        )

                        batch_size = micro_batch.batch_size[0]
                        max_seq_len = cp_layout.original_seq_len
                        labels_padded = torch.nested.to_padded_tensor(
                            torch.nested.nested_tensor_from_jagged(input_ids_rmpad_rolled, cu_seqlens),
                            padding=0,
                            output_size=(batch_size, max_seq_len),
                        )
                        pad_len = cp_context.global_sequence_length - max_seq_len
                        if pad_len > 0:
                            labels_padded = torch.nn.functional.pad(labels_padded, (0, pad_len), value=0)
                        local_labels = labels_padded[:, cp_context.local_sequence_start : cp_context.local_sequence_end]
                        local_lp = logprobs_from_logits(
                            logits=logits.reshape(-1, logits.shape[-1]),
                            labels=local_labels.reshape(-1),
                            inplace_backward=not calculate_entropy,
                        ).view(batch_size, cp_context.local_sequence_length)
                        differentiable = torch.is_grad_enabled()
                        full_lp = qwen3_8_flash_next_cp_all_gather(
                            local_lp, cp_context, sequence_dim=1, differentiable=differentiable
                        )[:, :max_seq_len]
                        full_lp = torch.nested.narrow(full_lp, 1, starts, seq_lengths, layout=torch.jagged)
                        log_probs = torch.nested.nested_tensor_from_jagged(
                            torch.cat([t for t in full_lp.unbind()]), cu_seqlens
                        )
                        if calculate_entropy:
                            full_ent = qwen3_8_flash_next_cp_all_gather(
                                entropy, cp_context, sequence_dim=1, differentiable=differentiable
                            )[:, :max_seq_len]
                            full_ent = torch.nested.narrow(full_ent, 1, starts, seq_lengths, layout=torch.jagged)
                            entropy = torch.nested.nested_tensor_from_jagged(
                                torch.cat([t for t in full_ent.unbind()]), cu_seqlens
                            )
                    else:
                        logits = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
                        logits_rmpad = torch.cat([t for t in logits.unbind()])
                        log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)
                        log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                        if calculate_entropy:
                            entropy = torch.nested.narrow(entropy, 1, starts, seq_lengths, layout=torch.jagged)
                            entropy_rmpad = torch.cat([t for t in entropy.unbind()])
                            entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy

        if (
            self.enable_routing_replay
            and tu.get_non_tensor_data(data=micro_batch, key="enable_routing_replay", default=False)
            and self._router_replay_mode == "R2"
            and bool(getattr(self, "_current_forward_only", False))
        ):
            from nemo_automodel.components.moe.router_replay import RouterReplay

            recorded = torch.stack(RouterReplay.collect(), dim=1).to(torch.int16)
            if cp_context is not None:
                from nemo_automodel.components.models.qwen3_8_flash_next.cp import qwen3_8_flash_next_cp_all_gather

                recorded = qwen3_8_flash_next_cp_all_gather(
                    recorded.unsqueeze(0), cp_context, sequence_dim=1, differentiable=False
                ).squeeze(0)[: cp_layout.original_seq_len]
            if pad_mode == DatasetPadMode.NO_PADDING:
                model_output["routed_experts"] = torch.nested.nested_tensor_from_jagged(
                    recorded, input_ids.offsets()
                )
            else:
                model_output["routed_experts"] = recorded

        return model_output

    def _compute_mtp_loss_and_metric(
        self, raw_output: Any, output_args: dict[str, Any], micro_batch: TensorDict
    ) -> tuple[torch.Tensor | None, float | None]:
        """Compute memory-chunked MTP CE loss and global-mean metric for one micro-batch."""
        if not tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True):
            raise NotImplementedError("AutomodelEngine MTP training requires use_remove_padding=True")
        mtp_per_depth_h = getattr(raw_output, "mtp_per_depth_h", None)
        if not mtp_per_depth_h:
            return None, None

        device = mtp_per_depth_h[0].device
        mtp_labels, mtp_mask = _build_mtp_targets_and_mask(micro_batch, device)
        cp_context = output_args.get("cp_context", None)
        if cp_context is not None:
            pad_len = cp_context.global_sequence_length - mtp_labels.shape[0]
            if pad_len > 0:
                mtp_labels = torch.nn.functional.pad(mtp_labels, (0, pad_len), value=0)
                mtp_mask = torch.nn.functional.pad(mtp_mask, (0, pad_len), value=False)
            start = cp_context.local_sequence_start
            end = cp_context.local_sequence_end
            local_labels = mtp_labels[start:end]
            local_mask = mtp_mask[start:end]
        else:
            local_labels = mtp_labels
            local_mask = mtp_mask

        mtp_h = mtp_per_depth_h[0].reshape(-1, mtp_per_depth_h[0].shape[-1])
        if mtp_h.shape[0] != local_labels.shape[0]:
            raise RuntimeError(
                f"MTP hidden length ({mtp_h.shape[0]}) != local labels length ({local_labels.shape[0]})"
            )

        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        lm_head = unwrapped.lm_head
        dp_cp_group = (
            self.device_mesh.get_group("dp_cp")
            if self.device_mesh is not None and "dp_cp" in self.device_mesh.mesh_dim_names
            else self.get_data_parallel_group()
        )
        lm_ctx = torch.no_grad() if self.mtp_detach_encoder else nullcontext()
        with lm_ctx:
            lm_weight = self._mtp_loss_fn.prepare_lm_weight(
                lm_head,
                model_config=getattr(unwrapped, "config", None),
                grad_reduce_group=dp_cp_group,
            )
            if (
                hasattr(self.distributed_config, "mp_policy")
                and self.distributed_config.mp_policy.param_dtype is not None
            ):
                lm_weight = lm_weight.to(self.distributed_config.mp_policy.param_dtype)
        if self.mtp_detach_encoder:
            lm_weight = lm_weight.detach()

        active_idx = local_mask.nonzero(as_tuple=False).squeeze(-1)
        if active_idx.numel() > 0:
            local_mtp_loss_sum = self._mtp_loss_fn(
                mtp_h[active_idx],
                local_labels[active_idx],
                lm_weight=lm_weight,
                lm_head=lm_head if hasattr(lm_head, "project") else None,
                logits_dtype=getattr(lm_head, "logits_dtype", None),
                grad_reduce_group=dp_cp_group,
            )
        else:
            lm_dummy = lm_weight.sum() * 0.0 if lm_weight.requires_grad else 0.0
            local_mtp_loss_sum = (mtp_h.sum() * 0.0 + lm_dummy).float()

        batch_mtp_num_tokens = tu.get_non_tensor_data(data=micro_batch, key="batch_mtp_num_tokens", default=0)
        dp_cp_size = get_dp_group_size(self.device_mesh, include_cp=True)
        dp_size = self.get_data_parallel_size()

        if batch_mtp_num_tokens and batch_mtp_num_tokens > 0:
            mtp_loss_scaled = (
                self.mtp_loss_scaling_factor * (local_mtp_loss_sum / float(batch_mtp_num_tokens)) * dp_cp_size
            )
            log_loss_sum = local_mtp_loss_sum.detach().float()
            cp_group = self._get_cp_group()
            if cp_group is not None:
                torch.distributed.all_reduce(log_loss_sum, op=torch.distributed.ReduceOp.SUM, group=cp_group)
            log_val = float((log_loss_sum / float(batch_mtp_num_tokens)).item()) * dp_size
        else:
            mtp_loss_scaled = local_mtp_loss_sum * 0.0
            log_val = 0.0

        return mtp_loss_scaled, log_val

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        """Run forward pass, compute loss, and return outputs."""
        device_name = get_device_name()
        micro_batch = micro_batch.to(get_device_id())
        self._current_forward_only = forward_only
        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)

        use_autocast = bool(getattr(self.engine_config, "force_hf", False))
        autocast_ctx = torch.autocast(device_type=device_name, dtype=torch.bfloat16) if use_autocast else nullcontext()
        with autocast_ctx:
            raw_output = self.module(
                **model_inputs,
                use_cache=False,
            )

            model_output = self.prepare_model_outputs(
                output=raw_output, output_args=output_args, micro_batch=micro_batch
            )

            if loss_function is not None:
                loss, metrics = loss_function(
                    model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss = torch.tensor(1.0, device=device_name)
                metrics = {}

            if self.enable_mtp_train and not forward_only:
                mtp_loss, mtp_loss_val = self._compute_mtp_loss_and_metric(raw_output, output_args, micro_batch)
                if mtp_loss is not None:
                    loss = loss + mtp_loss
                    metrics["actor/mtp_loss"] = Metric(value=mtp_loss_val, aggregation=AggregationType.SUM)

            # Detach before this lands in forward_backward_batch's output_lst; see detach_tree.
            output = {
                "model_output": detach_tree(model_output),
                "loss": loss.detach().item(),
                "metrics": metrics,
            }

            return loss, output
