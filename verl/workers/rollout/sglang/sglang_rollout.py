# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
from __future__ import annotations

import logging
import os
from typing import Generator

import ray
import torch
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.weight_sync.utils import _preprocess_tensor_for_update_weights
from sglang.srt.weight_sync.utils import update_weights as sgl_update_weights
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from verl.utils.distributed.device import get_device_id
from verl.utils.distributed.net_utils import is_valid_ipv6_address
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter
from verl.workers.rollout.sglang.patch.quant_refit_patch import LOADER_FQN, finalize_tensors
from verl.workers.rollout.sglang.patch.sglang_patch import apply_sglang_envs_patch
from verl.workers.rollout.sglang.utils.quant_utils import (
    resolve_sglang_quantization_config,
    uses_sglang_refit_loader,
)
from verl.workers.rollout.sglang.utils.sglang_utils import (
    DEEPSEEK_V4_FUSION_GROUPS,
    SGLANG_LORA_NAME,
    get_named_tensor_buckets,
    lora_base_kept_on_sleep,
    normalize_peft_config_for_sglang,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _uses_quantized_refit(config: RolloutConfig, model_config: HFModelConfig) -> bool:
    quantization_config = resolve_sglang_quantization_config(config, model_config)
    return quantization_config is not None and uses_sglang_refit_loader(quantization_config)


def _strip_lora_base_layer(name: str) -> str:
    """Drop the ``.base_layer`` segment ``replace_lora_wrapper()`` inserts for vLLM; SGLang
    has no such level and its loader raises KeyError on it."""
    return name.replace(".base_layer.", ".") if ".base_layer." in name else name


def _is_mtp_weight_name(name: str) -> bool:
    """Return True if a refit weight name belongs to the MTP head (``mtp.*``)."""
    if name.startswith("__fast_moe_preshard__:"):
        return name.split(":", 1)[1].startswith("mtp.")
    if name.startswith("__fast_moe_chunk__:"):
        return name.rsplit(":", 1)[-1].startswith("mtp.")
    return name.startswith("mtp.")


def _iter_target_collecting_draft(weights, draft_tensors: list[tuple[str, torch.Tensor]]):
    for name, tensor in weights:
        if _is_mtp_weight_name(name):
            draft_tensors.append((name, tensor.clone() if tensor._base is not None else tensor))
            continue
        yield name, tensor


async def _sgl_update_weights_compat(
    engine,
    params_batch: list[tuple[str, torch.Tensor]],
    device_mesh_key: str,
    device_mesh: DeviceMesh,
    load_format: str | None = None,
    selector: str = "all",
):
    """HTTP-safe wrapper around ``sglang.srt.weight_sync.utils.update_weights``.

    Upstream sglang@main calls ``get_parallel().pp_size`` and ``engine.serialize_tensors_per_rank``,
    which require an in-process SGLang Engine context; ``AsyncHttpServerAdapter`` runs in the
    trainer worker over HTTP (``pp_size=1``).
    """
    if hasattr(engine, "serialize_tensors_per_rank"):
        return await sgl_update_weights(
            engine=engine,
            params_batch=params_batch,
            device_mesh_key=device_mesh_key,
            device_mesh=device_mesh,
            load_format=load_format,
        )

    import torch.distributed as dist
    from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

    try:
        from sglang.srt.model_executor.model_runner import LocalSerializedTensor
    except ImportError:
        from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor

    monkey_patch_torch_reductions()
    tp_mesh = device_mesh[device_mesh_key]
    infer_tp_size = tp_mesh.mesh.size()[0]
    infer_tp_rank = tp_mesh.get_local_rank()
    tp_group = tp_mesh.get_group()
    tp_rank_zero = tp_mesh.mesh.tolist()[0]

    if load_format is None and params_batch:
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        processed = []
        offset = 0
        aligned = True
        for name, tensor in params_batch:
            t = _preprocess_tensor_for_update_weights(tensor.detach())
            if not t.is_contiguous():
                t = t.contiguous()
            if offset % t.dtype.itemsize != 0:
                aligned = False
            offset += t.numel() * t.dtype.itemsize
            processed.append((name, t))
        if not aligned:
            processed.sort(key=lambda item: item[1].dtype.itemsize, reverse=True)
        bucket = FlattenedTensorBucket(named_tensors=processed)
        payload = MultiprocessingSerializer.serialize(
            {"flattened_tensor": bucket.get_flattened_tensor(), "metadata": bucket.metadata}
        )
        gathered = [None for _ in range(infer_tp_size)] if infer_tp_rank == 0 else None
        dist.gather_object(obj=payload, object_gather_list=gathered, dst=tp_rank_zero, group=tp_group)
        resp = None
        if infer_tp_rank == 0:
            req = UpdateWeightsFromTensorReqInput(
                serialized_named_tensors=gathered,
                load_format="flattened_bucket",
                selector=selector,
            )
            resp = await engine.update_weights_from_tensor(req)
        dist.barrier(group=tp_group)
        del bucket, processed, payload
        return resp

    from verl.workers.rollout.sglang.utils.qwen4_fast_loader import (
        FAST_BUCKET_DATA_KEY,
        FAST_BUCKET_META_KEY,
        LOADER_FQN as QWEN4_FAST_LOADER_FQN,
    )

    if load_format == QWEN4_FAST_LOADER_FQN and params_batch:
        import json

        meta_entries = []
        views = []
        offset = 0
        target_dev = None
        for name, tensor in params_batch:
            t = _preprocess_tensor_for_update_weights(tensor.detach())
            if not t.is_contiguous():
                t = t.contiguous()
            if target_dev is None:
                target_dev = t.device
            flat_u8 = t.reshape(-1).view(torch.uint8)
            nbytes = flat_u8.numel()
            start_b = (offset + 15) & ~15
            end_b = start_b + nbytes
            meta_entries.append([name, list(t.shape), str(t.dtype), start_b, end_b])
            views.append((start_b, end_b, flat_u8))
            offset = end_b

        meta_bytes = json.dumps(meta_entries, separators=(",", ":")).encode("utf-8")
        meta_len = len(meta_bytes)
        tail_bytes = meta_bytes + meta_len.to_bytes(8, "little")
        data_offset = (offset + 15) & ~15
        total_bytes = data_offset + len(tail_bytes)
        data_buf = torch.empty(total_bytes, dtype=torch.uint8, device=target_dev)
        for start_b, end_b, flat_u8 in views:
            if end_b > start_b:
                data_buf[start_b:end_b].copy_(flat_u8)
        tail_cpu = torch.frombuffer(bytearray(tail_bytes), dtype=torch.uint8)
        data_buf[data_offset:].copy_(tail_cpu, non_blocking=False)

        named_tensors_batch = [
            (FAST_BUCKET_DATA_KEY, MultiprocessingSerializer.serialize(data_buf)),
        ]
        gathered = [None for _ in range(infer_tp_size)] if infer_tp_rank == 0 else None
        dist.gather_object(obj=named_tensors_batch, object_gather_list=gathered, dst=tp_rank_zero, group=tp_group)
        resp = None
        if infer_tp_rank == 0:
            named_tensors = [
                (group[0][0], LocalSerializedTensor(values=[part[1] for part in group]))
                for group in zip(*gathered, strict=True)
            ]
            req = UpdateWeightsFromTensorReqInput(
                serialized_named_tensors=[
                    MultiprocessingSerializer.serialize(named_tensors) for _ in range(infer_tp_size)
                ],
                load_format=load_format,
                selector=selector,
            )
            resp = await engine.update_weights_from_tensor(req)
        dist.barrier(group=tp_group)
        del data_buf, tail_cpu, views, named_tensors_batch
        return resp

    named_tensors_batch = [
        (name, MultiprocessingSerializer.serialize(_preprocess_tensor_for_update_weights(tensor.detach())))
        for name, tensor in params_batch
    ]
    gathered = [None for _ in range(infer_tp_size)] if infer_tp_rank == 0 else None
    dist.gather_object(obj=named_tensors_batch, object_gather_list=gathered, dst=tp_rank_zero, group=tp_group)
    if infer_tp_rank != 0:
        return None

    named_tensors = [
        (group[0][0], LocalSerializedTensor(values=[part[1] for part in group]))
        for group in zip(*gathered, strict=True)
    ]
    req = UpdateWeightsFromTensorReqInput(
        serialized_named_tensors=[MultiprocessingSerializer.serialize(named_tensors) for _ in range(infer_tp_size)],
        load_format=load_format,
        selector=selector,
    )
    return await engine.update_weights_from_tensor(req)


def _to_ipc_device(tensor: torch.Tensor) -> torch.Tensor:
    """Move a CPU tensor to the device, one at a time: sglang's IPC patch indexes a reducer slot
    that only device tensors have."""
    return tensor.to(get_device_id(), non_blocking=True) if tensor.device.type == "cpu" else tensor


apply_sglang_envs_patch()


# because chatCompletion is an async method, it makes the whole ray actor be an async actor
# which can not call loop.run_until_complete. So we need to make the engine to be an async class
class ServerAdapter(BaseRollout):
    """SGLang server adapter used in native http server mode, serve as http client to request SGLang server
    to resume/release/update weights and kv_cache.

    - hybrid mode: reside in each hybrid worker to sync weights between training engine and SGLang server.
    - standalone/colocated mode: just a dummy placeholder to occupy the GPU to prevent ray scheduling new GPU actor.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        device_mesh: DeviceMesh,
        replica_rank: int = -1,
    ):
        super().__init__(config, model_config, device_mesh)
        self._engine: AsyncHttpServerAdapter = None

        rank = int(os.environ["RANK"])
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        # PD asymmetric layout inflates per-replica footprint; must match
        # agent_loop.py:_initialize_llm_servers or trainer-to-replica mapping breaks.
        disagg = getattr(self.config, "disaggregation", None)
        prefill_tp = self.config.tensor_model_parallel_size
        if disagg is not None and getattr(disagg, "enabled", False):
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            rollout_world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * self.config.data_parallel_size
                * self.config.pipeline_model_parallel_size
            )
        else:
            rollout_world_size = prefill_tp * self.config.data_parallel_size * self.config.pipeline_model_parallel_size
        if replica_rank == -1:
            self.replica_rank = rank // rollout_world_size
        else:
            self.replica_rank = replica_rank
        self.rollout_rank = rank % rollout_world_size
        self.node_rank = self.rollout_rank // local_world_size
        self.local_rank = self.rollout_rank % local_world_size

        # Map each trainer rank to its co-located SGLang server so weight-update
        # IPC handles stay on the GPU where they were created. Offset math
        # assumes prefill_replicas == 1 (enforced by SGLangPDReplica); if that
        # ever lifts, update both this block and SGLangPDReplica.launch_servers.
        self._pd_role = None
        self._pd_server_index = None
        self._pd_tp_local_rank = None
        if disagg is not None and getattr(disagg, "enabled", False):
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            # Modulo by single-group footprint so if DP>1 is ever enabled,
            # each DP group's ranks resolve to the same role offsets.
            footprint = prefill_tp + disagg.decode_replicas * decode_tp
            local = self.rollout_rank % footprint
            if local < prefill_tp:
                self._pd_role = "prefill"
                self._pd_server_index = 0
                self._pd_tp_local_rank = local
            else:
                off = local - prefill_tp
                self._pd_role = "decode"
                self._pd_server_index = off // decode_tp
                self._pd_tp_local_rank = off % decode_tp
        self._has_server = (disagg is None or not getattr(disagg, "enabled", False)) or (self._pd_role is not None)

        # sleep_level controls what gets released during sleep/release:
        #   2 (default) = release weights + kv_cache (full sleep, merge path or adapter path with resync_base)
        #   1 = release kv_cache only (keep base weights, adapter path)
        # From config, not assigned after the first sync: sleep() branches on the same predicate.
        self.sleep_level = 1 if lora_base_kept_on_sleep(self.model_config) else 2

    async def _init_server_adapter(self):
        if self._engine is not None:
            return

        if not self._has_server:
            return

        # device_mesh is needed to gather cuda ipc handle to update weights.
        if self.device_mesh is None:
            assert torch.distributed.is_initialized(), "torch distributed must be initialized"
            infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
            infer_pp = self.config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = torch.distributed.get_world_size() // infer_world_size
            self.device_mesh = init_device_mesh(
                "cpu", mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

        # Only the role's TP-rank-0 builds an adapter; others participate in
        # FSDP collectives but skip HTTP dispatch.
        if self._pd_role is not None:
            if self._pd_tp_local_rank != 0:
                return
        else:
            if self.device_mesh["infer_tp"].get_local_rank() != 0:
                return

        if self._pd_role == "prefill":
            actor_name = f"sglang_server_{self.replica_rank}_0"
            timeout_kwargs = {}
        elif self._pd_role == "decode":
            actor_name = f"sglang_server_decode_{self.replica_rank}_{self._pd_server_index}"
            # Decode init on long-prompt workloads can stall past the default
            # (60s × 12); shorter timeout + fewer attempts avoids trainer lockup.
            timeout_kwargs = {"timeout": 10.0, "max_attempts": 2}
        else:
            actor_name = f"sglang_server_{self.replica_rank}_{self.node_rank}"
            timeout_kwargs = {}

        self.server_actor = ray.get_actor(actor_name)
        server_address, server_port = await self.server_actor.get_server_address.remote()
        admin_api_key = await self.server_actor.get_admin_api_key.remote()
        host = f"[{server_address}]" if is_valid_ipv6_address(server_address) else server_address
        logger.info(
            f"ServerAdapter {self._pd_role or 'colocated'}: "
            f"replica_rank={self.replica_rank}, rollout_rank={self.rollout_rank}, "
            f"server={host}:{server_port}, actor={actor_name}"
        )

        self._engine = AsyncHttpServerAdapter(
            model_path=self.model_config.local_path,
            host=host,
            port=server_port,
            launch_server=False,
            trust_remote_code=self.model_config.trust_remote_code,
            admin_api_key=admin_api_key,
            **timeout_kwargs,
        )

    def _is_server_tp_leader(self) -> bool:
        """True if this rank is TP-rank-0 of its server's group.

        In PD, the role's TP (prefill_tp or decode_tp) may differ from the
        config-level TP that device_mesh was built with, so use
        _pd_tp_local_rank when PD is active.
        """
        if self._pd_role is not None:
            return self._pd_tp_local_rank == 0
        return self.device_mesh["infer_tp"].get_local_rank() == 0

    def _get_mtp_sync_mode(self) -> str:
        """Return weight-sync mode across target and draft SGLang runners."""
        mtp_cfg = getattr(self.config, "mtp", None)
        model_mtp_cfg = getattr(self.model_config, "mtp", None)
        rollout_mtp = bool(mtp_cfg is not None and getattr(mtp_cfg, "enable", False) and getattr(mtp_cfg, "enable_rollout", False))
        train_mtp = bool(
            model_mtp_cfg is not None
            and getattr(model_mtp_cfg, "enable", False)
            and getattr(model_mtp_cfg, "enable_train", False)
        )
        if rollout_mtp and train_mtp:
            return "split"
        if rollout_mtp:
            return "target"
        if train_mtp:
            return "filter_mtp"
        return "all"

    def _get_weight_selector(self) -> str:
        """Select ``target`` when rollout-only MTP keeps frozen draft weights on SGLang."""
        return "target" if self._get_mtp_sync_mode() == "target" else "all"

    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.

        Args:
            tag: weights or kv_cache.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            await self._engine.resume_memory_occupation(tags=tags)

    async def release(self):
        """Release weights and kv cache in GPU memory.

        When sleep_level=1 (LoRA adapter mode), only releases kv_cache
        to keep base weights alive across training iterations.
        When sleep_level=2 (default/merge mode, or adapter mode with resync_base), releases everything.
        """
        await self._init_server_adapter()
        if self._engine is None:
            return
        if self._is_server_tp_leader() and self.config.free_cache_engine:
            if self.sleep_level == 1:
                tags = ["kv_cache"]
            else:
                tags = ["kv_cache", "weights"]
            await self._engine.release_memory_occupation(tags=tags)

    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int = None,
        wire_format: str = "named_tensors",
        **kwargs,
    ):
        """
        Update model weights using tensor buckets, similar to THUDM/slime's implementation.

        Notes:
          - For the best performance of `rebuild_cuda_tensor`, it is recommended to:
              1. Enable `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES`.
              2. Manually set `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
            when using Tensor Parallelism (TP >= 8).
          - See reference implementations in SLIME:
            - Main logic: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L452
            - runtime envs: https://github.com/THUDM/slime/blob/fb7605cc5fb09af0f9369d37f7192f12bddee577/slime/ray/ppo_actor.py#L39
        """
        await self._init_server_adapter()
        use_quantized_refit = _uses_quantized_refit(self.config, self.model_config)

        # Delta checkpoint-engine wire (standalone replicas): the generator yields
        # per-flush sparse payloads, applied in place through the verl custom
        # weight loader. Hybrid replicas pass full (name, tensor) pairs with no
        # wire_format kwarg and take the bucketed path below.
        if wire_format == "delta_flush":
            if use_quantized_refit:
                raise ValueError(
                    "SGLang MXFP8/MXFP4 custom refit is not supported with wire_format='delta_flush'; "
                    "use the regular bucketed weight sync"
                )
            await self._update_weights_delta(weights, global_steps=global_steps)
            return

        # All ranks MUST iterate the weights generator below — DTensor.full_tensor()
        # all_gather's across the FSDP group and skipping deadlocks the others.
        # Only HTTP dispatch is gated on self._engine.

        _prof = False
        _fast_refit = False
        peft_config, base_sync_done = kwargs.get("peft_config", None), kwargs.get("base_sync_done", False)
        if peft_config and base_sync_done:
            if self.device_mesh["infer_tp"].get_local_rank() == 0:
                # unload lora
                models_result = await self._engine.available_models()
                exists = any(item["id"] == SGLANG_LORA_NAME for item in models_result["data"])
                if exists:
                    await self._engine.unload_lora_adapter(SGLANG_LORA_NAME)

                # load lora by tensor
                serialize_peft_config, serialize_named_tensors = self.wrap_lora_params(peft_config, weights)
                from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput

                req = LoadLoRAAdapterFromTensorsReqInput(
                    lora_name=SGLANG_LORA_NAME,
                    config_dict=serialize_peft_config,
                    serialized_named_tensors=serialize_named_tensors,
                )
                # send http request
                await self._engine.load_lora_adapter_from_tensor(req)
        else:
            import time as _time

            _prof = os.environ.get("QWEN4_PROFILE_TIMING", "0") == "1" and self.device_mesh["infer_tp"].get_local_rank() == 0
            _fast_refit = not use_quantized_refit and os.environ.get("QWEN4_FAST_REFIT", "0") == "1"
            _fast_loader_fqn = None
            if _fast_refit:
                from verl.workers.rollout.sglang.utils.qwen4_fast_loader import LOADER_FQN as _QWEN4_FAST_LOADER_FQN

                _fast_loader_fqn = _QWEN4_FAST_LOADER_FQN

            update_weights_bucket_bytes = int(self.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
            fusion_groups = (
                DEEPSEEK_V4_FUSION_GROUPS
                if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4"
                else ()
            )
            sync_mode = self._get_mtp_sync_mode()
            draft_tensors: list[tuple[str, torch.Tensor]] = []
            if sync_mode == "split":
                first_selector = "target"
                first_stream = _iter_target_collecting_draft(weights, draft_tensors)
            elif sync_mode == "filter_mtp":
                first_selector = "all"
                first_stream = ((name, t) for name, t in weights if not _is_mtp_weight_name(name))
            else:
                first_selector = "target" if sync_mode == "target" else "all"
                first_stream = weights

            session_leader = self._engine is not None and self._is_server_tp_leader()
            _t_begin_sum = 0.0
            _t_gen_sum = 0.0
            _t_sync_sum = 0.0
            _t_end_sum = 0.0
            _n_buckets = 0
            _n_tensors = 0
            _n_bytes = 0

            async def _sync_one_phase(phase_weights, phase_selector: str, include_finalize: bool) -> None:
                nonlocal _t_begin_sum, _t_gen_sum, _t_sync_sum, _t_end_sum, _n_buckets, _n_tensors, _n_bytes
                _tb_begin0 = _time.perf_counter() if _prof else 0.0
                if session_leader:
                    resp = await self._engine.begin_weight_update(selector=phase_selector)
                    if resp and resp.get("success") is False:
                        raise RuntimeError(f"begin_weight_update failed (selector={phase_selector}): {resp}")
                if _prof:
                    _t_begin_sum += _time.perf_counter() - _tb_begin0
                try:
                    _bucket_iter = get_named_tensor_buckets(
                        phase_weights, update_weights_bucket_bytes, fusion_groups=fusion_groups
                    )
                    while True:
                        _tb0 = _time.perf_counter() if _prof else 0.0
                        try:
                            params_batch = await _bucket_iter.__anext__()
                        except StopAsyncIteration:
                            break
                        _tb1 = _time.perf_counter() if _prof else 0.0
                        if _prof:
                            _t_gen_sum += _tb1 - _tb0
                            _n_buckets += 1
                            _n_tensors += len(params_batch)
                            _n_bytes += sum(t.numel() * t.element_size() for _, t in params_batch)

                        load_format = _fast_loader_fqn
                        if use_quantized_refit:
                            load_format = LOADER_FQN
                        resp = await _sgl_update_weights_compat(
                            engine=self._engine,
                            params_batch=[(_strip_lora_base_layer(name), _to_ipc_device(t)) for name, t in params_batch],
                            device_mesh_key="infer_tp",
                            device_mesh=self.device_mesh,
                            load_format=load_format,
                            selector=phase_selector,
                        )
                        if _prof:
                            _t_sync_sum += _time.perf_counter() - _tb1
                        if resp and resp.get("success") is False:
                            raise RuntimeError(f"update_weights_from_tensor failed (selector={phase_selector}): {resp}")
                    if include_finalize and use_quantized_refit:
                        resp = await _sgl_update_weights_compat(
                            engine=self._engine,
                            params_batch=[(name, _to_ipc_device(t)) for name, t in finalize_tensors()],
                            device_mesh_key="infer_tp",
                            device_mesh=self.device_mesh,
                            load_format=LOADER_FQN,
                            selector=phase_selector,
                        )
                        if resp and resp.get("success") is False:
                            raise RuntimeError(f"finalize update_weights_from_tensor failed: {resp}")
                finally:
                    _t_end0 = _time.perf_counter() if _prof else 0.0
                    if session_leader:
                        end_resp = await self._engine.end_weight_update()
                        if end_resp and end_resp.get("success") is False:
                            raise RuntimeError(f"end_weight_update failed (selector={phase_selector}): {end_resp}")
                    if _prof:
                        _t_end_sum += _time.perf_counter() - _t_end0

            await _sync_one_phase(first_stream, first_selector, include_finalize=True)
            if sync_mode == "split" and draft_tensors:
                await _sync_one_phase(iter(draft_tensors), "draft", include_finalize=False)
                draft_tensors.clear()

        _t_fl0 = _time.perf_counter() if _prof else 0.0
        if self._engine is not None and self._is_server_tp_leader():
            await self._engine.flush_cache()
            if global_steps is not None:
                await self.server_actor.set_global_steps.remote(global_steps)
        if _prof:
            _t_fl1 = _time.perf_counter()
            print(
                f"[QWEN4_PROFILE_SYNC] fast={int(_fast_refit)} buckets={_n_buckets} tensors={_n_tensors} "
                f"mb={_n_bytes / (1024 ** 2):.1f} | begin={_t_begin_sum:.3f}s bucket_gen={_t_gen_sum:.3f}s "
                f"sgl_ipc={_t_sync_sum:.3f}s end={_t_end_sum:.3f}s flush={_t_fl1 - _t_fl0:.3f}s",
                flush=True,
            )

    async def _update_weights_delta(self, flushes, global_steps: int = None) -> None:
        """Apply the delta engine's sparse flushes in place.

        ``flushes`` is ``CheckpointEngine.receive_weights``'s generator of
        ``(named_tensors, is_last)`` items: one sentinel-encoded flush at a time,
        already resident on this worker's GPU. Every rank of the replica consumes
        the generator (the gather below is collective); TP0 posts one
        ``update_weights_from_tensor`` per flush with ``load_format`` pointing at
        the verl delta loader, and the radix cache is flushed only on the last
        flush of the stream.
        """
        assert self._pd_role is None, "delta checkpoint engine does not support PD disaggregation"
        applied = 0
        for named, is_last in flushes:
            await self._update_weights_delta_flush(named, flush_cache=is_last)
            applied += 1
            del named
        if self._engine is not None and self._is_server_tp_leader() and global_steps is not None:
            await self.server_actor.set_global_steps.remote(global_steps)
        logger.info("delta apply v=%s flushes=%d (in-place via sglang loader)", global_steps, applied)

    async def _update_weights_delta_flush(self, params_batch, flush_cache: bool) -> None:
        """Hand one sparse flush to the colocated SGLang server via same-GPU CUDA IPC.

        SPMD across the replica's CheckpointEngineWorkers: every rank serializes its
        local GPU copy, TP0 gathers the IPC handles and posts one
        ``update_weights_from_tensor`` with ``load_format`` pointing at the verl
        loader. Same flow as ``sglang.srt.weight_sync.utils.update_weights``, inlined
        so the radix cache is flushed only on the stream's last flush instead of on
        every bucket. Checksum is re-verified inside each SGLang worker (fail loud).
        """
        import torch.distributed as dist
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        try:
            from sglang.srt.model_executor.model_runner import LocalSerializedTensor
        except ImportError:  # moved out of model_runner in sglang 0.5.16
            from sglang.srt.model_executor.model_runner_components.weight_updater import LocalSerializedTensor

        from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN

        monkey_patch_torch_reductions()
        mesh = self.device_mesh["infer_tp"]
        tp_size = mesh.mesh.size()[0]
        serialized = [(name, MultiprocessingSerializer.serialize(t.detach())) for name, t in params_batch]

        gathered = [None for _ in range(tp_size)] if mesh.get_local_rank() == 0 else None
        dist.gather_object(
            obj=serialized,
            object_gather_list=gathered,
            dst=mesh.mesh.tolist()[0],
            group=mesh.get_group(),
        )
        if mesh.get_local_rank() != 0:
            return

        named_tensors = [
            (group[0][0], LocalSerializedTensor(values=[part[1] for part in group]))
            for group in zip(*gathered, strict=True)
        ]
        req = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(named_tensors) for _ in range(tp_size)],
            load_format=LOADER_FQN,
            flush_cache=flush_cache,
            selector=self._get_weight_selector(),
        )
        await self._engine.update_weights_from_tensor(req)

    def wrap_lora_params(self, peft_config: dict, weights: Generator[tuple[str, torch.Tensor]]):
        # peft config
        peft_config_json = normalize_peft_config_for_sglang(peft_config)

        # lora weights
        processed_weights: dict[str, torch.Tensor] = {
            name: _to_ipc_device(_preprocess_tensor_for_update_weights(tensor.detach())) for name, tensor in weights
        }

        # One serialized copy per TP rank, same field and shape as the weight sync above.
        tp_size = self.device_mesh["infer_tp"].mesh.size()[0]
        serialized_named_tensors = [MultiprocessingSerializer.serialize(processed_weights) for _ in range(tp_size)]

        return peft_config_json, serialized_named_tensors
