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
import os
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

import verl.utils.torch_functional as verl_F
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_id, get_device_name
from verl.utils.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.config import AutomodelEngineConfig, AutomodelOptimizerConfig, HFModelConfig

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, enable_full_determinism, postprocess_batch_func, prepare_micro_batches
from .utils import (
    build_automodel_model,
    build_distributed_config_from_engine_config,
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

        self.mode = None
        self.rank = torch.distributed.get_rank()
        self._rollout_weight_quantizer = None
        self._saved_ckpt_paths: list[str] = []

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

        self._is_aligned_mode = bool(
            self.engine_config.backend_config and self.engine_config.backend_config.get("aligned_mode", False)
        )
        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)
        if self._is_aligned_mode:
            torch.utils.deterministic.fill_uninitialized_memory = False

        rr_cfg = getattr(self.engine_config, "router_replay", None)
        self._router_replay_mode: str = getattr(rr_cfg, "mode", "disabled")
        self.enable_routing_replay: bool = self._router_replay_mode != "disabled"
        self._active_rr_action: Optional[str] = None
        self._forward_params: set[str] = set()
        self._forward_has_var_kw: bool = True
        self._packed_alignment: int = 1

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload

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
        sig = inspect.signature(unwrapped.forward)
        self._forward_params = set(sig.parameters.keys())
        self._forward_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        self._packed_alignment = int(getattr(unwrapped, "_packed_alignment", 1) or 1)
        if self.enable_routing_replay:
            from nemo_automodel.components.moe.router_replay import RouterReplay

            if not RouterReplay.instances():
                raise RuntimeError(
                    f"router_replay.mode={self._router_replay_mode!r} is enabled, but no RouterReplay "
                    "instances were registered during model construction."
                )
        log_gpu_memory_usage("After Automodel model build", logger=logger)

        if not self.engine_config.forward_only:
            self.optimizer = self._build_optimizer(self.module)
            # maybe shard optimizer for MegatronFSDP
            maybe_fully_shard_optimizer(self.module, self.optimizer, self.distributed_config)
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

        target = f"{config.optimizer_impl}.{config.optimizer}"
        opt_kwargs = {
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "eps": config.eps,
            "betas": tuple(config.betas),
        }

        if config.master_weights:
            opt_kwargs["master_weights"] = config.master_weights
        if config.store_param_remainders:
            opt_kwargs["store_param_remainders"] = config.store_param_remainders

        _short_to_torch = {
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "fp16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.float32": torch.float32,
            "torch.float16": torch.float16,
        }
        for attr in ("exp_avg_dtype", "exp_avg_sq_dtype", "master_weight_dtype"):
            val = getattr(config, attr, None)
            if val is not None:
                opt_kwargs[attr] = _short_to_torch.get(val, val)

        if config.override_optimizer_config:
            opt_kwargs.update(config.override_optimizer_config)

        optimizers = automodel_build_optimizer(module, (target, opt_kwargs), device_mesh=self.device_mesh)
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

    def _get_cp_pad_multiple(self) -> int:
        import math

        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        cfg = getattr(unwrapped, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        compress_ratios = getattr(text_cfg, "compress_ratios", None) or ()
        lcm = math.lcm(*(int(r) for r in compress_ratios if int(r) > 0), 1)
        return max(int(self._packed_alignment), lcm, 1)

    def _build_packed_layout(self, input_ids: torch.Tensor):
        """Mirror DeepseekV41ForCausalLM's packed_layout alignment when _packed_alignment > 1."""
        if self._packed_alignment <= 1 or "seq_lens" not in self._forward_params:
            return None
        from nemo_automodel.components.models.deepseek_v41.packing import packed_layout

        seq_lens = input_ids.offsets().diff().to(torch.int32).unsqueeze(0)
        total_nnz = int(input_ids.values().shape[0])
        return packed_layout(
            seq_lens,
            seq_lens_padded=None,
            input_shape=(1, total_nnz),
            alignment=self._packed_alignment,
            minimum_length=total_nnz,
        )

    def _shard_routed_experts_for_cp(
        self,
        targets: torch.Tensor,
        *,
        seq_dim: int,
        cp_size: int,
        cp_rank: int,
        pad_multiple: int,
    ) -> torch.Tensor:
        """Pad and slice RouterReplay expert indices to match Automodel's contiguous CP shard."""
        divisor = cp_size * max(int(pad_multiple or 1), 2)
        seq_len = targets.shape[seq_dim]
        pad_len = (-seq_len) % divisor
        if pad_len:
            pad_shape = list(targets.shape)
            pad_shape[seq_dim] = pad_len
            pad_tensor = targets.new_zeros(pad_shape)
            targets = torch.cat((targets, pad_tensor), dim=seq_dim)
        local_seq = targets.shape[seq_dim] // cp_size
        start = cp_rank * local_seq
        return targets.narrow(seq_dim, start, local_seq).contiguous()

    def _microbatch_router_replay_ctx(self, micro_batch: TensorDict, rr_action: Optional[str]):
        """Build per-microbatch RouterReplay context covering both forward and backward."""
        if rr_action is None:
            return nullcontext()

        from nemo_automodel.components.moe.router_replay import RouterReplay

        if rr_action == "record":
            return RouterReplay.record()

        if rr_action == "replay":
            routed = micro_batch.get("routed_experts", None)
            if routed is None:
                raise RuntimeError(
                    "router_replay REPLAY: micro_batch missing 'routed_experts'. "
                    "Verify that compute_log_prob (R2) or the rollout path (R3) "
                    "attached routed_experts to the batch before this engine call."
                )
            use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
            cp_size = self._get_cp_size()
            cp_rank = self.device_mesh.get_local_rank("cp") if cp_size > 1 else 0
            if use_remove_padding:
                targets = (routed.values() if routed.is_nested else routed).to(torch.int64)
                layout = self._build_packed_layout(micro_batch["input_ids"])
                if layout is not None:
                    targets = layout.pack(targets.unsqueeze(0), fill=0).squeeze(0)
                if cp_size > 1:
                    targets = self._shard_routed_experts_for_cp(
                        targets,
                        seq_dim=0,
                        cp_size=cp_size,
                        cp_rank=cp_rank,
                        pad_multiple=self._get_cp_pad_multiple(),
                    )
            else:
                if routed.is_nested:
                    batch_size = micro_batch.batch_size[0]
                    max_seq_len = int(micro_batch["input_ids"].offsets().diff().max().item())
                    routed = torch.nested.to_padded_tensor(
                        routed, padding=0, output_size=(batch_size, max_seq_len, *routed.shape[2:])
                    )
                if cp_size > 1:
                    routed = self._shard_routed_experts_for_cp(
                        routed,
                        seq_dim=1,
                        cp_size=cp_size,
                        cp_rank=cp_rank,
                        pad_multiple=self._get_cp_pad_multiple(),
                    )
                targets = routed.reshape(-1, *routed.shape[2:]).to(torch.int64)
            return RouterReplay.replay(list(targets.unbind(dim=1)))

        raise ValueError(f"Unsupported router replay action: {rr_action!r}")

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())
        cp_size = self._get_cp_size()
        if cp_size > 1:
            tu.assign_non_tensor(data, sp_size=cp_size)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        rr_active = self.enable_routing_replay and tu.get_non_tensor_data(
            data, "enable_routing_replay", default=self.enable_routing_replay
        )
        rr_action = None
        if rr_active:
            rr_action = "record" if (self._router_replay_mode == "R2" and forward_only) else "replay"

        if self._is_aligned_mode:
            from nemo_automodel.components.moe.aligned_ops import sglang_aligned_context

            if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names:
                ep_group = self.moe_mesh["ep"].get_group()
                ep_size = self.moe_mesh["ep"].size()
                ep_rank = self.moe_mesh.get_local_rank("ep")
            else:
                ep_group = None
                ep_size = 1
                ep_rank = 0
            aligned_ctx = sglang_aligned_context(ep_group=ep_group, ep_size=ep_size, ep_rank=ep_rank)
        else:
            aligned_ctx = nullcontext()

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

        with aligned_ctx:
            try:
                self._active_rr_action = rr_action
                num_micro_batches = len(micro_batches)
                for i, micro_batch in enumerate(micro_batches):
                    # Signal final backward for MoE
                    if not forward_only and i == num_micro_batches - 1:
                        prepare_for_final_backward([self.module])

                    rr_ctx = self._microbatch_router_replay_ctx(micro_batch, rr_action)
                    with rr_ctx, ctx:
                        loss, meta_info = self.forward_step(
                            micro_batch, loss_function=loss_function, forward_only=forward_only
                        )
                        if not forward_only:
                            loss.backward()
                    output_lst.append(meta_info)

                return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
            finally:
                self._active_rr_action = None
                if rr_active:
                    from nemo_automodel.components.moe.router_replay import RouterReplay

                    RouterReplay.clear_indices()

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def optimizer_step(self):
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
            return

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
                offload_automodel_optimizer(self.optimizer)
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

        # Save model weights (DCP torch_save by default, or safetensors/consolidated if hf_model/PEFT requested)
        if "model" in save_contents or "hf_model" in save_contents:
            self.checkpointer.save_model(self.module, local_path)

        # Save optimizer and LR scheduler state
        if "optimizer" in save_contents and self.optimizer is not None:
            scheduler_list = [self.lr_scheduler] if self.lr_scheduler is not None else None
            self.checkpointer.save_optimizer(self.optimizer, self.module, local_path, scheduler=scheduler_list)

        # Save per-rank 4-stream RNG state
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

    def set_rollout_weight_quantizer(self, quantizer) -> None:
        self._rollout_weight_quantizer = quantizer

    def _quantize_for_rollout(self, per_tensor_param):
        if self._rollout_weight_quantizer is None:
            return per_tensor_param
        return self._rollout_weight_quantizer(per_tensor_param)

    def get_per_tensor_param(self, **kwargs):
        unwrapped = getattr(self.module, "_fsdp_wrapped_module", self.module)
        peft_config = None
        if hasattr(unwrapped, "peft_config") and not self.model_config.lora.get("merge", False):
            raw_peft = unwrapped.peft_config
            peft_config = raw_peft.get("default", None) if isinstance(raw_peft, dict) else raw_peft

        adapter = getattr(unwrapped, "state_dict_adapter", None)
        stream_from_cpu = bool(self._is_offload_param and adapter is not None and peft_config is None)
        if not stream_from_cpu:
            load_automodel_model_to_gpu(self.module)

        params = self.module.state_dict()

        if adapter is not None and peft_config is None:
            frozen_names = {
                pname.replace("_checkpoint_wrapped_module.", "")
                for pname, p in self.module.named_parameters()
                if not p.requires_grad
            }

            def param_generator():
                dev = get_device_id()
                step_count = 0
                try:
                    for name, param in params.items():
                        clean_name = name.replace("_checkpoint_wrapped_module.", "")
                        if clean_name in frozen_names:
                            continue
                        temp_gpu_refs = ()
                        if stream_from_cpu and not param.is_cuda:
                            if isinstance(param, DTensor):
                                loc_gpu = param.to_local().to(dev, non_blocking=False)
                                param_gpu = DTensor.from_local(
                                    loc_gpu,
                                    param.device_mesh,
                                    param.placements,
                                    shape=param.shape,
                                    stride=param.stride(),
                                )
                                temp_gpu_refs = (loc_gpu, param_gpu)
                            else:
                                param_gpu = param.to(dev, non_blocking=False)
                                temp_gpu_refs = (param_gpu,)
                        else:
                            param_gpu = param

                        if (
                            isinstance(param_gpu, DTensor)
                            and "ep" in param_gpu.device_mesh.mesh_dim_names
                            and clean_name.endswith((".gate_and_up_projs", ".down_projs"))
                            and hasattr(adapter, "moe_config")
                        ):
                            from nemo_automodel.components.moe.state_dict_utils import get_expert_slice_for_rank
                            from torch.distributed.tensor import Replicate, Shard

                            mesh = param_gpu.device_mesh
                            ep_dim = mesh.mesh_dim_names.index("ep")
                            if any(
                                i != ep_dim and isinstance(pl, Shard) and mesh.size(i) > 1
                                for i, pl in enumerate(param_gpu.placements)
                            ):
                                target_placements = [
                                    Shard(0) if i == ep_dim else Replicate()
                                    for i in range(len(param_gpu.placements))
                                ]
                                param_gpu = param_gpu.redistribute(mesh, target_placements)

                            n_experts = adapter.moe_config.n_routed_experts
                            local_tensor, _, _ = get_expert_slice_for_rank(param_gpu, n_experts)
                            ep_group = mesh.get_group("ep")
                            ep_rank = mesh.get_local_rank("ep")
                            ep_size = mesh["ep"].size()
                            experts_per_rank = n_experts // ep_size
                            remainder = n_experts % ep_size
                            layer_num = re.search(r"layers\.(\d+)", clean_name).group(1)
                            hf_prefix = getattr(adapter, "_hf_prefix", "model.")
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
                                    s_exp = remainder * (experts_per_rank + 1) + (src_ep_rank - remainder) * experts_per_rank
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
                                            yield from adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.gate_proj.weight",
                                                w_gate,
                                                quantization=False,
                                            )
                                            yield from adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.up_proj.weight",
                                                w_up,
                                                quantization=False,
                                            )
                                            del w_gate, w_up
                                        else:
                                            w_up = w.transpose(0, 1).contiguous()
                                            yield from adapter.convert_single_tensor_to_hf(
                                                f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.up_proj.weight",
                                                w_up,
                                                quantization=False,
                                            )
                                            del w_up
                                    else:
                                        w_down = w.transpose(0, 1).contiguous()
                                        yield from adapter.convert_single_tensor_to_hf(
                                            f"{hf_prefix}layers.{layer_num}.{expert_seg}.{eid}.down_proj.weight",
                                            w_down,
                                            quantization=False,
                                        )
                                        del w_down
                                del buf
                            del local_tensor, param_gpu, temp_gpu_refs
                            if stream_from_cpu:
                                torch.cuda.empty_cache()
                        else:
                            unsharded_tensor = param_gpu.full_tensor() if isinstance(param_gpu, DTensor) else param_gpu
                            yield from adapter.convert_single_tensor_to_hf(
                                clean_name, unsharded_tensor, quantization=False
                            )
                            del unsharded_tensor, param_gpu, temp_gpu_refs
                            step_count += 1
                            if stream_from_cpu and step_count % 16 == 0:
                                torch.cuda.empty_cache()
                finally:
                    if self._is_offload_param:
                        offload_automodel_model_to_cpu(self.module)
                    torch.cuda.empty_cache()

            return self._quantize_for_rollout(param_generator()), peft_config

        params = convert_weight_keys(params, unwrapped)

        def param_generator():
            try:
                for name, param in params.items():
                    unsharded_tensor = param.full_tensor() if isinstance(param, DTensor) else param
                    yield name, unsharded_tensor
            finally:
                if self._is_offload_param:
                    offload_automodel_model_to_cpu(self.module)

        return self._quantize_for_rollout(param_generator()), peft_config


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

        output_args = {}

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
            cp_mesh = self._get_cp_mesh()
            if cp_mesh is not None:
                if "packed_seq_ids" not in self._forward_params or "cp_group" not in self._forward_params:
                    raise RuntimeError(
                        f"Context parallelism (cp_size={self._get_cp_size()}) requires a model whose forward "
                        "accepts prepared packed_seq_ids and cp_group (e.g. DeepseekV41ForCausalLM)."
                    )
                from nemo_automodel.components.models.deepseek_v41.cp import shard_cp_batch

                pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
                seq_lens = input_ids.offsets().diff().to(torch.int32).unsqueeze(0)
                pack_layout = self._build_packed_layout(input_ids)
                packed_len = (
                    int(pack_layout.source_indices.shape[1])
                    if pack_layout is not None
                    else int(input_ids_rmpad.shape[1])
                )
                cp_batch = {
                    "input_ids": input_ids_rmpad,
                    "seq_lens": seq_lens,
                    "labels": input_ids_rmpad_rolled.unsqueeze(0),
                }
                _, sharded_batch, shard_layout = shard_cp_batch(
                    cp_mesh,
                    None,
                    cp_batch,
                    loss_mask=temperature_rmpad.unsqueeze(0),
                    padding_token_id=pad_token_id,
                    pad_multiple=self._get_cp_pad_multiple(),
                    packed_alignment=self._packed_alignment,
                )
                output_args["cp_pack_layout"] = pack_layout
                output_args["cp_packed_len"] = packed_len
                output_args["cp_padded_seq_len"] = int(shard_layout.padded_seq_len)
                output_args["input_ids_rmpad_rolled"] = sharded_batch["labels"].squeeze(0)
                output_args["temperature_rmpad"] = sharded_batch["loss_mask"].squeeze(0)
                model_inputs = {
                    "input_ids": sharded_batch["input_ids"],
                    "attention_mask": sharded_batch["attention_mask"],
                    "position_ids": sharded_batch["position_ids"],
                    "packed_seq_ids": sharded_batch["packed_seq_ids"],
                    "cp_group": sharded_batch["cp_group"],
                }
            else:
                output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
                output_args["temperature_rmpad"] = temperature_rmpad

                model_inputs = {
                    "input_ids": input_ids_rmpad,
                    "attention_mask": None,
                    "position_ids": position_ids_rmpad,
                }

                # V2: For TE attention backend pass cu_seqlens; for non-TE packed models (e.g. DeepSeek-V4.1)
                # pass per-document seq_lens and qkv_format="thd".
                if self.engine_config.attn_implementation == "te":
                    cu_seqlens = input_ids.offsets().to(torch.int32)
                    max_seqlen = cu_seqlens.diff().max().item()
                    model_inputs["qkv_format"] = "thd"
                    model_inputs["cu_seqlens"] = cu_seqlens.unsqueeze(0)
                    model_inputs["max_seqlen"] = max_seqlen
                elif "seq_lens" in self._forward_params:
                    model_inputs["seq_lens"] = input_ids.offsets().diff().to(torch.int32).unsqueeze(0)
                    if "qkv_format" in self._forward_params:
                        model_inputs["qkv_format"] = "thd"
                    if self._active_rr_action == "record":
                        output_args["packed_layout"] = self._build_packed_layout(input_ids)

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
                    position_ids_padded = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, 4, max_seq_len)
                    ).transpose(0, 1)
                else:
                    position_ids_padded = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, max_seq_len)
                    )

                attention_mask_list = [torch.ones_like(t, dtype=torch.int32) for t in loss_mask]
                attention_mask = torch.nested.as_nested_tensor(attention_mask_list, layout=torch.jagged)
                attention_mask_padded = torch.nested.to_padded_tensor(
                    attention_mask, padding=0, output_size=(batch_size, max_seq_len)
                )

                cp_mesh = self._get_cp_mesh()
                if cp_mesh is not None:
                    if "cp_group" not in self._forward_params:
                        raise RuntimeError(
                            f"Context parallelism (cp_size={self._get_cp_size()}) requires a model whose forward "
                            "accepts cp_group."
                        )
                    from nemo_automodel.components.models.deepseek_v41.cp import shard_cp_batch

                    labels_jagged = torch.nested.nested_tensor_from_jagged(
                        input_ids_rmpad_rolled, input_ids.offsets()
                    )
                    labels_padded = torch.nested.to_padded_tensor(
                        labels_jagged, padding=-100, output_size=(batch_size, max_seq_len)
                    )
                    temp_padded = temperature.unsqueeze(1).expand(batch_size, max_seq_len).contiguous()
                    cp_batch = {
                        "input_ids": input_ids_padded,
                        "attention_mask": attention_mask_padded,
                        "position_ids": position_ids_padded,
                        "labels": labels_padded,
                    }
                    _, sharded_batch, shard_layout = shard_cp_batch(
                        cp_mesh,
                        None,
                        cp_batch,
                        loss_mask=temp_padded,
                        padding_token_id=pad_token_id,
                        pad_multiple=self._get_cp_pad_multiple(),
                    )
                    output_args["cp_max_seq_len"] = int(max_seq_len)
                    output_args["cp_padded_seq_len"] = int(shard_layout.padded_seq_len)
                    output_args["cp_labels_local"] = sharded_batch["labels"]
                    output_args["cp_temperature_local"] = sharded_batch["loss_mask"]
                    model_inputs = {
                        "input_ids": sharded_batch["input_ids"],
                        "attention_mask": sharded_batch["attention_mask"],
                        "position_ids": sharded_batch["position_ids"],
                        "cp_group": sharded_batch["cp_group"],
                    }
                else:
                    model_inputs = {
                        "input_ids": input_ids_padded,
                        "attention_mask": attention_mask_padded,
                        "position_ids": position_ids_padded,
                    }

            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True

        model_inputs.update(multi_modal_inputs)
        model_inputs.update(extra_args)

        return model_inputs, output_args

    def _autocast_ctx(self):
        if self._is_aligned_mode or self.engine_config.batch_invariant or self.engine_config.mp_output_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16)

    @staticmethod
    def _entropy_needs_grad(forward_only: bool, loss_function, micro_batch: TensorDict) -> bool:
        if forward_only:
            return False
        loss_cfg = getattr(loss_function, "keywords", {}).get("config", None) if loss_function is not None else None
        if loss_cfg is not None and hasattr(loss_cfg, "entropy_coeff"):
            return bool(loss_cfg.entropy_coeff != 0)
        if hasattr(micro_batch, "non_tensor_keys") and "entropy_coeff" in micro_batch.non_tensor_keys():
            return bool(tu.get_non_tensor_data(micro_batch, "entropy_coeff", default=0) != 0)
        return True

    def prepare_model_outputs(
        self, output, output_args, micro_batch: TensorDict, forward_only: bool = False, loss_function=None
    ):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        batch_invariant = bool(self.engine_config.batch_invariant)
        entropy_needs_grad = self._entropy_needs_grad(forward_only, loss_function, micro_batch)

        if isinstance(output, torch.Tensor):
            from types import SimpleNamespace

            output = SimpleNamespace(logits=output)

        model_output = {}
        input_ids = micro_batch["input_ids"]

        cp_group = self._get_cp_group()
        if use_remove_padding:
            input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
            temperature_rmpad = output_args["temperature_rmpad"]
            safe_labels = input_ids_rmpad_rolled.clamp_min(0) if cp_group is not None else input_ids_rmpad_rolled
            safe_temp = (
                torch.where(input_ids_rmpad_rolled >= 0, temperature_rmpad, torch.ones_like(temperature_rmpad))
                if cp_group is not None
                else temperature_rmpad
            )

            if use_fused_kernels:
                log_probs = output.log_probs.squeeze(0)
                entropy_rmpad = output.entropy.squeeze(0)
            else:
                logits_rmpad = output.logits.squeeze(0)
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits_rmpad, DTensor):
                    logits_rmpad = logits_rmpad.full_tensor()
                unscaled_logits_rmpad = logits_rmpad
                if calculate_entropy or not batch_invariant:
                    scaled_logits_rmpad = logits_rmpad / safe_temp.clamp(min=1e-8).unsqueeze(-1).to(
                        logits_rmpad.dtype
                    )
                else:
                    scaled_logits_rmpad = logits_rmpad

                if calculate_entropy:
                    # V6: Keep diagnostic entropy out of the autograd graph when entropy_coeff == 0 or forward_only.
                    entropy_ctx = nullcontext() if entropy_needs_grad else torch.no_grad()
                    with entropy_ctx:
                        if not self.engine_config.entropy_checkpointing:
                            if self.engine_config.entropy_from_logits_with_chunking:
                                entropy_rmpad = self.compute_entropy_from_logits(
                                    scaled_logits_rmpad,
                                    chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                                )
                            else:
                                entropy_rmpad = self.compute_entropy_from_logits(scaled_logits_rmpad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, scaled_logits_rmpad
                            )

                # V3: When batch_invariant=True, pass unscaled logits + temperature directly to FP32 log_softmax
                # without pre-division, and canonicalize -0.0.
                inplace_backward = not (calculate_entropy and entropy_needs_grad)
                log_probs = logprobs_from_logits(
                    logits=unscaled_logits_rmpad if batch_invariant else scaled_logits_rmpad,
                    labels=safe_labels,
                    inplace_backward=inplace_backward,
                    batch_invariant=batch_invariant,
                    temperature=safe_temp if batch_invariant else None,
                )
                if batch_invariant:
                    log_probs = log_probs + 0.0

            if cp_group is not None:
                from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence

                packed_len = output_args["cp_packed_len"]
                pack_layout = output_args.get("cp_pack_layout")
                log_probs = gather_sequence(log_probs.unsqueeze(0), cp_group)[:, :packed_len]
                log_probs = pack_layout.restore(log_probs).squeeze(0) if pack_layout is not None else log_probs.squeeze(0)
                if calculate_entropy:
                    entropy_rmpad = gather_sequence(entropy_rmpad.unsqueeze(0), cp_group)[:, :packed_len]
                    entropy_rmpad = (
                        pack_layout.restore(entropy_rmpad).squeeze(0)
                        if pack_layout is not None
                        else entropy_rmpad.squeeze(0)
                    )

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                if calculate_entropy:
                    entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:
            response_length = tu.get_non_tensor_data(data=micro_batch, key="max_response_length", default=1024)
            if use_fused_kernels:
                log_probs = output.log_probs[:, -response_length - 1 : -1]
                entropy = output.entropy[:, -response_length - 1 : -1]
            else:
                logits = output.logits
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits, DTensor):
                    logits = logits.full_tensor()
                unscaled_logits = logits
                temperature_1d = output_args["temperature"]
                if cp_group is not None:
                    labels_local = output_args["cp_labels_local"]
                    temp_local = output_args["cp_temperature_local"]
                    safe_temp_local = torch.where(labels_local >= 0, temp_local, torch.ones_like(temp_local))
                    temperature_bcast = safe_temp_local.unsqueeze(-1)
                else:
                    temperature_bcast = temperature_1d.unsqueeze(-1).unsqueeze(-1)
                if calculate_entropy or not batch_invariant:
                    scaled_logits = logits / temperature_bcast.clamp(min=1e-8).to(logits.dtype)
                else:
                    scaled_logits = logits

                if calculate_entropy:
                    entropy_ctx = nullcontext() if entropy_needs_grad else torch.no_grad()
                    with entropy_ctx:
                        if not self.engine_config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(scaled_logits)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, scaled_logits)

                if pad_mode == DatasetPadMode.NO_PADDING:
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                    input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
                    if cp_group is not None:
                        from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence

                        max_seq_len = output_args["cp_max_seq_len"]
                        labels_local = output_args["cp_labels_local"]
                        temp_local = output_args["cp_temperature_local"]
                        safe_temp_local = torch.where(labels_local >= 0, temp_local, torch.ones_like(temp_local))
                        src_logits = unscaled_logits if batch_invariant else scaled_logits
                        lp_local = logprobs_from_logits(
                            logits=src_logits,
                            labels=labels_local.clamp_min(0),
                            batch_invariant=batch_invariant,
                            temperature=safe_temp_local if batch_invariant else None,
                        )
                        if batch_invariant:
                            lp_local = lp_local + 0.0
                        lp_full = gather_sequence(lp_local, cp_group)[:, :max_seq_len].contiguous()
                        lp_src = torch.nested.narrow(lp_full, 1, starts, seq_lengths, layout=torch.jagged)
                        log_probs = torch.cat([t for t in lp_src.unbind()])
                        if calculate_entropy:
                            entropy_full = gather_sequence(entropy, cp_group)[:, :max_seq_len].contiguous()
                            entropy = torch.nested.narrow(entropy_full, 1, starts, seq_lengths, layout=torch.jagged)
                            entropy_rmpad = torch.cat([t for t in entropy.unbind()])
                            entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                    elif batch_invariant:
                        logits_src = torch.nested.narrow(unscaled_logits, 1, starts, seq_lengths, layout=torch.jagged)
                        logits_rmpad = torch.cat([t for t in logits_src.unbind()])
                        temperature_rmpad = verl_F.expand_as_nested(temperature_1d, input_ids).values()
                        log_probs = (
                            logprobs_from_logits(
                                logits=logits_rmpad,
                                labels=input_ids_rmpad_rolled,
                                batch_invariant=True,
                                temperature=temperature_rmpad,
                            )
                            + 0.0
                        )
                    else:
                        logits_src = torch.nested.narrow(scaled_logits, 1, starts, seq_lengths, layout=torch.jagged)
                        logits_rmpad = torch.cat([t for t in logits_src.unbind()])
                        log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)
                    log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                    if calculate_entropy and cp_group is None:
                        entropy = torch.nested.narrow(entropy, 1, starts, seq_lengths, layout=torch.jagged)
                        entropy_rmpad = torch.cat([t for t in entropy.unbind()])
                        entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy

        # V4: Collect recorded MoE routing indices in RECORD mode (R2 compute_log_prob).
        if self._active_rr_action == "record":
            from nemo_automodel.components.moe.router_replay import RouterReplay

            recorded = torch.stack(RouterReplay.collect(), dim=1)
            if use_remove_padding:
                if cp_group is not None:
                    from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence

                    packed_len = output_args["cp_packed_len"]
                    pack_layout = output_args.get("cp_pack_layout")
                    recorded = gather_sequence(recorded.unsqueeze(0), cp_group)[:, :packed_len]
                    recorded = pack_layout.restore(recorded).squeeze(0) if pack_layout is not None else recorded.squeeze(0)
                else:
                    layout = output_args.get("packed_layout")
                    if layout is not None:
                        recorded = layout.restore(recorded.unsqueeze(0)).squeeze(0)
                model_output["routed_experts"] = torch.nested.nested_tensor_from_jagged(
                    recorded.to(torch.int16), input_ids.offsets()
                )
            else:
                batch_size = micro_batch.batch_size[0]
                seq_lengths = input_ids.offsets().diff()
                max_seq_len = int(seq_lengths.max().item())
                if cp_group is not None:
                    from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence

                    padded_seq_len = output_args["cp_padded_seq_len"]
                    local_seq = padded_seq_len // self._get_cp_size()
                    recorded_3d = recorded.reshape(batch_size, local_seq, *recorded.shape[1:])
                    recorded_3d = gather_sequence(recorded_3d, cp_group)[:, :max_seq_len]
                else:
                    recorded_3d = recorded.reshape(batch_size, max_seq_len, *recorded.shape[1:])
                unpadded = torch.cat([recorded_3d[b, : int(seq_lengths[b].item())] for b in range(batch_size)], dim=0)
                model_output["routed_experts"] = torch.nested.nested_tensor_from_jagged(
                    unpadded.to(torch.int16), input_ids.offsets()
                )

        return model_output

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        """Run forward pass, compute loss, and return outputs."""
        device_name = get_device_name()
        micro_batch = micro_batch.to(get_device_id())
        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)

        forward_kwargs = dict(model_inputs)
        if self._forward_has_var_kw or "use_cache" in self._forward_params:
            forward_kwargs["use_cache"] = False

        with self._autocast_ctx():
            raw_output = self.module(**forward_kwargs)

        model_output = self.prepare_model_outputs(
            output=raw_output,
            output_args=output_args,
            micro_batch=micro_batch,
            forward_only=forward_only,
            loss_function=loss_function,
        )

        if loss_function is not None:
            loss, metrics = loss_function(
                model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
            )
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device_name)
            metrics = {}

        # Detach before this lands in forward_backward_batch's output_lst; see detach_tree.
        output = {
            "model_output": detach_tree(model_output),
            "loss": loss.detach().item(),
            "metrics": metrics,
        }

        return loss, output
