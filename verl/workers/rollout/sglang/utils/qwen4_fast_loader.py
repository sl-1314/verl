# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Fast bucketed weight loader for Qwen4-MoE SGLang refit via ``--custom-weight-loader``."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable

import torch

logger = logging.getLogger(__name__)

LOADER_FQN = "verl.workers.rollout.sglang.utils.qwen4_fast_loader.apply_fast_weights"
FAST_BUCKET_DATA_KEY = "__fast_bucket_data__"
FAST_BUCKET_META_KEY = "__fast_bucket_meta__"

_STR_TO_DTYPE = {
    "torch.float8_e4m3fn": torch.float8_e4m3fn,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.int64": torch.int64,
    "torch.int32": torch.int32,
    "torch.uint8": torch.uint8,
    "torch.bool": torch.bool,
}


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    dt = _STR_TO_DTYPE.get(dtype_str)
    if dt is not None:
        return dt
    return getattr(torch, dtype_str.rsplit(".", 1)[-1])


def _get_params_dict(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    cached = getattr(model, "_qwen4_fast_params_dict", None)
    if cached is None:
        cached = dict(model.named_parameters(remove_duplicate=False))
        model._qwen4_fast_params_dict = cached
    return cached


def _apply_chunked_moe(
    params_dict: dict[str, torch.nn.Parameter],
    spec: str,
    tensor: torch.Tensor,
) -> None:
    # spec: "<s_exp>:<e_exp>:<kind>:<tp_size>:<tp_rank>:<prefix>"
    s_str, e_str, kind, tp_sz_str, tp_rk_str, prefix = spec.split(":", 5)
    s_exp, e_exp = int(s_str), int(e_str)
    tp_size, tp_rank = int(tp_sz_str), int(tp_rk_str)
    if tp_size <= 0:
        from sglang.srt.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
    prefix = prefix.replace("model.language_model.", "model.")
    if prefix.startswith("mtp."):
        prefix = "model." + prefix[len("mtp.") :]

    if kind == "w13_w":
        param = params_dict[f"{prefix}.w13_weight"]
        inter = tensor.shape[1] // 2
        shard = inter // tp_size
        off = tp_rank * shard
        dst = param.data[s_exp:e_exp]
        dst[:, :shard, :].copy_(tensor[:, off : off + shard, :])
        dst[:, shard:, :].copy_(tensor[:, inter + off : inter + off + shard, :])
    elif kind == "w13_s":
        param = params_dict[f"{prefix}.w13_weight_scale_inv"]
        inter_blocks = tensor.shape[1] // 2
        dst = param.data[s_exp:e_exp]
        s_shard = dst.shape[1] // 2
        if inter_blocks >= tp_size:
            off = tp_rank * s_shard
            dst[:, :s_shard, :].copy_(tensor[:, off : off + s_shard, :])
            dst[:, s_shard:, :].copy_(tensor[:, inter_blocks + off : inter_blocks + off + s_shard, :])
        else:
            # e.g. TP=8 with inter=512 (shard=64 < block_size=128): mirrors _refined_block_scale_loader
            src_idx = (tp_rank * inter_blocks) // tp_size
            dst[:, :1, :].copy_(tensor[:, src_idx : src_idx + 1, :])
            dst[:, 1:2, :].copy_(tensor[:, inter_blocks + src_idx : inter_blocks + src_idx + 1, :])
    elif kind == "w2_w":
        param = params_dict[f"{prefix}.w2_weight"]
        inter = tensor.shape[2]
        shard = inter // tp_size
        off = tp_rank * shard
        param.data[s_exp:e_exp].copy_(tensor[:, :, off : off + shard])
    elif kind == "w2_s":
        param = params_dict[f"{prefix}.w2_weight_scale_inv"]
        inter_blocks = tensor.shape[2]
        dst = param.data[s_exp:e_exp]
        s_shard = dst.shape[2]
        if inter_blocks >= tp_size:
            off = tp_rank * s_shard
            dst.copy_(tensor[:, :, off : off + s_shard])
        else:
            src_idx = (tp_rank * inter_blocks) // tp_size
            dst.copy_(tensor[:, :, src_idx : src_idx + 1])
    else:
        raise ValueError(f"Unknown fast MoE chunk kind: {kind!r}")


def apply_fast_weights(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Apply a packed fast-refit bucket directly onto SGLang Qwen4 parameters."""
    tensors = dict(named_tensors)
    data_buf = tensors[FAST_BUCKET_DATA_KEY]
    if FAST_BUCKET_META_KEY in tensors:
        meta_bytes = bytes(tensors[FAST_BUCKET_META_KEY].cpu().numpy().tobytes())
    else:
        meta_len = int.from_bytes(bytes(data_buf[-8:].cpu().numpy().tobytes()), "little")
        meta_bytes = bytes(data_buf[-8 - meta_len : -8].cpu().numpy().tobytes())
    meta_entries = json.loads(meta_bytes.decode("utf-8"))

    params_dict = _get_params_dict(model)
    dense_batch: list[tuple[str, torch.Tensor]] = []

    for name, shape, dtype_str, start_b, end_b in meta_entries:
        dtype = _resolve_dtype(dtype_str)
        t = data_buf[start_b:end_b].view(dtype).reshape(shape)
        if name.startswith("__fast_moe_preshard__:"):
            target_key = name.split(":", 1)[1].replace("model.language_model.", "model.")
            if target_key.startswith("mtp."):
                target_key = "model." + target_key[len("mtp.") :]
            param = params_dict.get(target_key)
            if param is None:
                raise KeyError(f"Fast refit target parameter {target_key!r} not found in SGLang model")
            n_e = t.shape[0]
            dst = param.data[:n_e]
            if dst.shape != t.shape or dst.dtype != t.dtype:
                raise RuntimeError(
                    f"Fast refit shape/dtype mismatch for {target_key}: "
                    f"dst={tuple(dst.shape)}/{dst.dtype} vs src={tuple(t.shape)}/{t.dtype}"
                )
            dst.copy_(t)
        elif name.startswith("__fast_moe_chunk__:"):
            _apply_chunked_moe(params_dict, name.split(":", 1)[1], t)
        else:
            dense_batch.append((name, t))

    if dense_batch:
        model.load_weights(dense_batch)
