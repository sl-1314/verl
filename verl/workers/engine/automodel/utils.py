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

"""Utility functions for the Automodel engine integration."""

import os

import torch
import torch.distributed

from verl.utils.distributed.device import get_device_id, get_torch_device


def get_dp_rank(device_mesh, include_cp=False):
    """Get data-parallel rank from device mesh."""
    if device_mesh is None:
        return 0
    if include_cp and "cp" in device_mesh.mesh_dim_names and device_mesh["cp"].size() > 1:
        return device_mesh.get_local_rank("dp_cp")
    return device_mesh.get_local_rank("dp")


def get_tp_rank(device_mesh):
    """Get tensor-parallel rank from device mesh."""
    if device_mesh is None or "tp" not in device_mesh.mesh_dim_names or device_mesh["tp"].size() == 1:
        return 0
    return device_mesh.get_local_rank("tp")


def get_pp_rank(device_mesh):
    """Get pipeline-parallel rank from device mesh."""
    if device_mesh is None or "pp" not in device_mesh.mesh_dim_names or device_mesh["pp"].size() == 1:
        return 0
    return device_mesh.get_local_rank("pp")


def get_dp_group_size(device_mesh, include_cp=False):
    """Get data-parallel group size from device mesh."""
    if device_mesh is None:
        return torch.distributed.get_world_size()
    if include_cp and "cp" in device_mesh.mesh_dim_names and device_mesh["cp"].size() > 1:
        return device_mesh["dp_cp"].size()
    if "dp" in device_mesh.mesh_dim_names:
        return device_mesh["dp"].size()
    return torch.distributed.get_world_size()


def maybe_fully_shard_optimizer(model, optimizer, distributed_config):
    """Call fully_shard_optimizer for MegatronFSDP strategy."""
    from nemo_automodel.components.distributed.config import MegatronFSDPConfig

    if isinstance(distributed_config, MegatronFSDPConfig) and torch.distributed.get_world_size() > 1:
        from megatron_fsdp.fully_shard import fully_shard_optimizer

        fully_shard_optimizer(model, optimizer)


def build_distributed_setup_from_engine_config(engine_config, world_size):
    """Build Automodel DistributedSetup from engine config.

    Args:
        engine_config: AutomodelEngineConfig instance.
        world_size: Total number of processes in the job.

    Returns:
        DistributedSetup instance containing mesh_context, strategy_config, and moe_parallel_config.
    """
    from nemo_automodel.components.distributed.config import (
        DDPConfig,
        DistributedSetup,
        FSDP2Config,
        MegatronFSDPConfig,
        MoEParallelizerConfig,
    )
    from nemo_automodel.components.distributed.mesh import ParallelismSizes

    strategy = engine_config.distributed_strategy

    if strategy == "fsdp2":
        from torch.distributed.fsdp import MixedPrecisionPolicy

        from verl.utils.tensor.torch_dtypes import PrecisionType

        output_dtype = (
            None
            if engine_config.mp_output_dtype is None
            else PrecisionType.to_dtype(engine_config.mp_output_dtype)
        )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=PrecisionType.to_dtype(engine_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(engine_config.mp_reduce_dtype),
            output_dtype=output_dtype,
            cast_forward_inputs=getattr(engine_config, "mp_cast_forward_inputs", False),
        )

        distributed_config = FSDP2Config(
            sequence_parallel=engine_config.sequence_parallel,
            mp_policy=mp_policy,
            activation_checkpointing=engine_config.activation_checkpointing,
            defer_fsdp_grad_sync=engine_config.defer_fsdp_grad_sync,
        )

    elif strategy == "megatron_fsdp":
        distributed_config = MegatronFSDPConfig(
            activation_checkpointing=engine_config.activation_checkpointing,
        )

    elif strategy == "ddp":
        distributed_config = DDPConfig(
            activation_checkpointing=engine_config.activation_checkpointing,
        )

    else:
        raise ValueError(f"Unsupported distributed_strategy: {strategy}")

    moe_parallel_config = None
    if engine_config.ep_size > 1:
        moe_kwargs = dict(engine_config.moe_config) if engine_config.moe_config else {}
        if hasattr(distributed_config, "mp_policy"):
            moe_kwargs.setdefault("mp_policy", distributed_config.mp_policy)
        moe_parallel_config = MoEParallelizerConfig(**moe_kwargs)

    return DistributedSetup.build(
        strategy=distributed_config,
        parallelism_sizes=ParallelismSizes(
            tp_size=engine_config.tp_size,
            pp_size=engine_config.pp_size,
            cp_size=engine_config.cp_size,
            ep_size=engine_config.ep_size,
            dp_replicate_size=engine_config.dp_replicate_size,
        ),
        moe_parallel_config=moe_parallel_config,
        activation_checkpointing=engine_config.activation_checkpointing,
        world_size=world_size,
    )


def build_distributed_config_from_engine_config(engine_config, world_size):
    """Build v5 distributed config, device_mesh, and moe_mesh from engine config.

    Args:
        engine_config: AutomodelEngineConfig instance.
        world_size: Total number of processes in the job.

    Returns:
        Tuple of (distributed_config, device_mesh, moe_mesh).
    """
    setup = build_distributed_setup_from_engine_config(engine_config, world_size)
    return setup.strategy_config, setup.mesh_context.device_mesh, setup.mesh_context.moe_mesh


def build_automodel_model(
    model_config,
    engine_config,
    distributed_config,
    device_mesh,
    moe_mesh,
    distributed_setup=None,
):
    """Build a model using NeMoAutoModelForCausalLM.from_pretrained().

    Args:
        model_config: HFModelConfig with model path and settings.
        engine_config: AutomodelEngineConfig with distributed settings.
        distributed_config: FSDP2Config, MegatronFSDPConfig, or DDPConfig instance.
        device_mesh: Pre-created device mesh (or None for DDP).
        moe_mesh: Pre-created MoE mesh (or None).
        distributed_setup: Optional pre-built DistributedSetup.

    Returns:
        A HuggingFace model with Automodel's distributed infrastructure applied.
    """
    from nemo_automodel._transformers.auto_model import NeMoAutoModelForCausalLM
    from nemo_automodel.components.distributed.config import DistributedSetup, MoEParallelizerConfig
    from nemo_automodel.components.distributed.mesh import MeshContext

    kwargs = {}

    if engine_config.enable_fp8:
        from nemo_automodel.components.quantization.fp8 import FP8Config

        kwargs["fp8_config"] = FP8Config()

    if engine_config.enable_compile:
        from nemo_automodel.components.utils.compile_utils import CompileConfig

        kwargs["compile_config"] = CompileConfig()

    from transformers import AutoConfig

    try:
        _cfg = AutoConfig.from_pretrained(model_config.path, trust_remote_code=model_config.trust_remote_code)
    except ValueError as error:
        lookup_error = error.__cause__ or error.__context__
        if isinstance(lookup_error, KeyError) and lookup_error.args == ("qwen4_moe",):
            from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen4MoeConfig

            AutoConfig.register("qwen4_moe", Qwen4MoeConfig)
            _cfg = AutoConfig.from_pretrained(model_config.path, trust_remote_code=model_config.trust_remote_code)
        else:
            raise
    _arch = (getattr(_cfg, "architectures", None) or [""])[0].lower()
    _model_type = str(getattr(_cfg, "model_type", "") or "").lower()
    _has_custom_automodel_arch = any(
        tok in _arch or tok in _model_type for tok in ("qwen4", "flashnext", "qwen3_8_flash_next", "deepseek_v4")
    )
    if getattr(engine_config, "force_hf", False):
        kwargs["force_hf"] = True
    elif (
        engine_config.ep_size <= 1
        and engine_config.cp_size <= 1
        and engine_config.dp_replicate_size <= 1
        and ("qwen" in _arch or "llama" in _arch)
        and not _has_custom_automodel_arch
    ):
        kwargs["force_hf"] = True

    if engine_config.backend_config and not kwargs.get("force_hf", False):
        from dataclasses import fields as _dc_fields
        from nemo_automodel.components.models.common.utils import BackendConfig

        backend_kwargs = dict(engine_config.backend_config)
        if any(f.name == "kv_fp4_quant" for f in _dc_fields(BackendConfig)):
            backend_kwargs.setdefault("kv_fp4_quant", bool(getattr(engine_config, "kv_fp4_quant", False)))
        if backend_kwargs.get("fp8_native", False) and getattr(engine_config, "forward_only", False):
            backend_kwargs["fp8_keep_master_weights"] = False
        kwargs["backend"] = BackendConfig(**backend_kwargs)

    if not kwargs.get("force_hf", False):
        cfg_moe_overrides = getattr(engine_config, "moe_overrides", None)
        if cfg_moe_overrides:
            moe_overrides = dict(kwargs.get("moe_overrides") or {})
            for key, val in dict(cfg_moe_overrides).items():
                if val is not None:
                    moe_overrides[key] = val
            if moe_overrides:
                kwargs["moe_overrides"] = moe_overrides

    rr_mode = getattr(getattr(engine_config, "router_replay", None), "mode", "disabled")
    if rr_mode != "disabled" and not getattr(engine_config, "forward_only", False) and not kwargs.get("force_hf", False):
        from nemo_automodel.components.moe.router_replay import RouterReplay

        RouterReplay.clear_registry()
        moe_overrides = dict(kwargs.get("moe_overrides") or {})
        moe_overrides["enable_routing_replay"] = True
        kwargs["moe_overrides"] = moe_overrides

    if hasattr(_cfg, "vision_config") or "conditionalgeneration" in _arch:
        kwargs["language_model_only"] = bool(getattr(engine_config, "language_model_only", True))

    if distributed_setup is None:
        moe_parallel_config = None
        if engine_config.ep_size > 1:
            moe_kwargs = dict(engine_config.moe_config) if engine_config.moe_config else {}
            if hasattr(distributed_config, "mp_policy"):
                moe_kwargs.setdefault("mp_policy", distributed_config.mp_policy)
            moe_parallel_config = MoEParallelizerConfig(**moe_kwargs)
        distributed_setup = DistributedSetup(
            mesh_context=MeshContext(device_mesh=device_mesh, moe_mesh=moe_mesh),
            strategy_config=distributed_config,
            moe_parallel_config=moe_parallel_config,
            activation_checkpointing=engine_config.activation_checkpointing,
        )

    kwargs["attn_implementation"] = engine_config.attn_implementation

    from verl.utils.tensor.torch_dtypes import PrecisionType

    kwargs["torch_dtype"] = PrecisionType.to_dtype(engine_config.model_dtype)

    model_mtp = getattr(model_config, "mtp", None)
    if (
        model_mtp is not None
        and getattr(model_mtp, "enable", False)
        and not getattr(engine_config, "forward_only", False)
    ):
        mtp_train = bool(getattr(model_mtp, "enable_train", False))
        if kwargs.get("force_hf", False):
            if mtp_train:
                raise NotImplementedError("AutomodelEngine MTP training is not supported with force_hf=True.")
        else:
            has_mtp_cfg = (
                hasattr(_cfg, "mtp_num_hidden_layers")
                or hasattr(getattr(_cfg, "text_config", None), "mtp_num_hidden_layers")
                or hasattr(_cfg, "num_nextn_predict_layers")
                or "qwen3_8_flash_next" in _arch
                or "qwen4" in _arch
            )
            if mtp_train or has_mtp_cfg:
                kwargs["num_nextn_predict_layers"] = 1
                kwargs["mtp_enable_train"] = mtp_train
                kwargs["mtp_loss_scaling_factor"] = float(getattr(model_mtp, "mtp_loss_scaling_factor", 0.1))
                kwargs["mtp_detach_encoder"] = bool(getattr(model_mtp, "detach_encoder", False))

    model = NeMoAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_config.path,
        distributed_setup=distributed_setup,
        trust_remote_code=model_config.trust_remote_code,
        **kwargs,
    )

    if bool(getattr(engine_config, "kv_fp4_quant", False)) and not kwargs.get("force_hf", False):
        _ensure_automodel_kv_fp4_quant(model)

    return model


def _ensure_automodel_kv_fp4_quant(model) -> None:
    """Enable FP4 compressed-KV fake-quant on Qwen4 QSA layers (native or runtime fallback)."""
    qsa_modules = [
        mod
        for mod in model.modules()
        if type(mod).__name__ == "Qwen3_8_FlashNextQSAAttention"
    ]
    if not qsa_modules:
        return
    if all(hasattr(mod, "kv_fp4_quant") for mod in qsa_modules):
        for mod in qsa_modules:
            mod.kv_fp4_quant = True
        return

    # Fallback for prebuilt images whose Automodel predates native BackendConfig.kv_fp4_quant
    from nemo_automodel.components.models.qwen3_8_flash_next import layers as _qwen4_layers
    from verl.workers.engine.automodel.fp4_fake_quant import fake_quant_compressed_kv

    if not getattr(_qwen4_layers, "_verl_kv_fp4_patched", False):
        _orig_qsa_gqa_attention = _qwen4_layers.qsa_gqa_attention

        def _wrapped_qsa_gqa_attention(query, key, value, *args, **kwargs):
            key = fake_quant_compressed_kv(key)
            value = fake_quant_compressed_kv(value)
            return _orig_qsa_gqa_attention(query, key, value, *args, **kwargs)

        _qwen4_layers.qsa_gqa_attention = _wrapped_qsa_gqa_attention
        _qwen4_layers._verl_kv_fp4_patched = True


def _qwen4_to_pinned_cpu(t: torch.Tensor, key, cache: dict) -> torch.Tensor:
    if t.device.type == "cpu":
        return t
    from torch.distributed.tensor import DTensor

    if isinstance(t, DTensor):
        loc = t._local_tensor
        if loc.device.type == "cpu":
            return t
        if loc.numel() == 0:
            return DTensor(loc.cpu(), t._spec, requires_grad=t.requires_grad)
        buf = cache.get(key)
        if buf is None or buf.shape != loc.shape or buf.dtype != loc.dtype:
            buf = torch.empty(loc.shape, dtype=loc.dtype, pin_memory=True)
            cache[key] = buf
        buf.copy_(loc, non_blocking=True)
        return DTensor(buf, t._spec, requires_grad=t.requires_grad)
    if t.numel() == 0:
        return t.cpu()
    buf = cache.get(key)
    if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
        buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        cache[key] = buf
    buf.copy_(t, non_blocking=True)
    return buf


def _qwen4_to_gpu_from_cpu(t: torch.Tensor, device) -> torch.Tensor:
    if t.device.type != "cpu":
        return t
    from torch.distributed.tensor import DTensor

    if isinstance(t, DTensor):
        loc = t._local_tensor
        if loc.device.type != "cpu":
            return t
        g = torch.empty(loc.shape, dtype=loc.dtype, device=device)
        if loc.numel() > 0:
            g.copy_(loc, non_blocking=True)
        return DTensor(g, t._spec, requires_grad=t.requires_grad)
    g = torch.empty(t.shape, dtype=t.dtype, device=device)
    if t.numel() > 0:
        g.copy_(t, non_blocking=True)
    return g


@torch.no_grad()
def offload_automodel_model_to_cpu(model, empty_cache=True):
    """Offload an FSDP2-wrapped model to CPU (reshard, move to CPU, optional cache clear)."""
    if all(p.device.type == "cpu" for p in model.parameters()):
        return
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

    for module in model.modules():
        state = _get_module_fsdp_state(module)
        if state is None:
            continue
        fsdp_param_group = state._fsdp_param_group

        if fsdp_param_group is None:
            continue

        fsdp_param_group._training_state = TrainingState.IDLE

    model.reshard()
    if os.environ.get("QWEN4_PINNED_OFFLOAD", "0") == "1":
        cache = getattr(model, "_qwen4_model_pin_cache", None)
        if cache is None:
            cache = {}
            model._qwen4_model_pin_cache = cache
        param_keys, grad_keys, buf_keys = {}, {}, {}
        for mod in model.modules():
            mid = id(mod)
            for k, p in mod._parameters.items():
                if p is not None:
                    param_keys[id(p)] = (mid, k, "p")
                    if p.grad is not None:
                        grad_keys[id(p.grad)] = (mid, k, "g")
            for k, b in mod._buffers.items():
                if b is not None:
                    buf_keys[id(b)] = (mid, k, "b")
        fallback_idx = [0]

        def _fn(t):
            tid = id(t)
            key = param_keys.get(tid) or grad_keys.get(tid) or buf_keys.get(tid)
            if key is None:
                key = ("other", fallback_idx[0])
                fallback_idx[0] += 1
            return _qwen4_to_pinned_cpu(t, key, cache)

        model._apply(_fn)
        get_torch_device().synchronize()
    else:
        model.cpu()
    if empty_cache:
        get_torch_device().empty_cache()


@torch.no_grad()
def load_automodel_model_to_gpu(model):
    """Load model back to GPU."""
    device = get_device_id()
    if all(p.device.type == "cuda" for p in model.parameters()):
        return
    if os.environ.get("QWEN4_PINNED_OFFLOAD", "0") == "1":
        model._apply(lambda t: _qwen4_to_gpu_from_cpu(t, device))
        get_torch_device().synchronize()
    else:
        model.to(device, non_blocking=True)


@torch.no_grad()
def offload_automodel_optimizer(optimizer, empty_cache=True):
    """Offload optimizer state to CPU."""
    optimizer.__dict__.pop("_nemo_fused_adam_plans", None)
    if not optimizer.state:
        return
    import time as _time
    _prof = os.environ.get("QWEN4_PROFILE_TIMING", "0") == "1" and (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    _t0 = _time.perf_counter() if _prof else 0.0
    use_pinned = os.environ.get("QWEN4_PINNED_OFFLOAD", "0") == "1"
    cache = None
    if use_pinned:
        cache = getattr(optimizer, "_qwen4_optim_pin_cache", None)
        if cache is None:
            cache = {}
            optimizer._qwen4_optim_pin_cache = cache
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            pid = id(param)
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    if use_pinned:
                        state[key] = _qwen4_to_pinned_cpu(value, (pid, key), cache)
                    else:
                        state[key] = value.to("cpu", non_blocking=True)
    _t1 = _time.perf_counter() if _prof else 0.0
    if empty_cache:
        get_torch_device().synchronize()
        _t2 = _time.perf_counter() if _prof else 0.0
        get_torch_device().empty_cache()
        _t3 = _time.perf_counter() if _prof else 0.0
    else:
        get_torch_device().synchronize()
        _t2 = _t3 = _time.perf_counter() if _prof else 0.0
    if _prof:
        print(
            f"[QWEN4_PROFILE_OPTIM_OFFLOAD] pinned={int(use_pinned)} entries={len(cache) if cache else 0} | "
            f"loop={_t1 - _t0:.3f}s sync={_t2 - _t1:.3f}s empty={_t3 - _t2:.3f}s",
            flush=True,
        )


@torch.no_grad()
def load_automodel_optimizer(optimizer, device_id):
    """Load optimizer state back to GPU."""
    optimizer.__dict__.pop("_nemo_fused_adam_plans", None)
    if not optimizer.state:
        return
    use_pinned = os.environ.get("QWEN4_PINNED_OFFLOAD", "0") == "1"
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                    if use_pinned:
                        state[key] = _qwen4_to_gpu_from_cpu(value, device_id)
                    else:
                        state[key] = value.to(device_id, non_blocking=True)
    if use_pinned:
        get_torch_device().synchronize()
