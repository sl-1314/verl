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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from verl.utils.qat.compressed_tensors import Fp8ConfigWeightQuantizer
from verl.utils.sglang.sglang_quant_utils import set_default_sglang_quantization_backends
from verl.workers.rollout.sglang_rollout.http_server_engine import AsyncHttpServerAdapter
from verl.workers.rollout.sglang_rollout.utils import (
    build_deepseek_v4_fusion_groups,
    get_named_tensor_buckets,
)


def _collect_buckets(pairs, bucket_bytes, fusion_groups):
    async def _run():
        out = []
        async for batch in get_named_tensor_buckets(iter(pairs), bucket_bytes, fusion_groups=fusion_groups):
            out.append(batch)
        return out

    return asyncio.run(_run())


def test_build_deepseek_v4_fusion_groups_mixed_compress_ratios():
    hf_config = SimpleNamespace(
        text_config=SimpleNamespace(compress_ratios=[0, 0, 2, 2, 1, 1]),
    )
    groups = build_deepseek_v4_fusion_groups(hf_config)

    # Layer 2 (ratio=2) has paired wkv + wgate; Layer 4 (ratio=1) has wkv only;
    # Layer 12 must not collide with Layer 2 suffix matching.
    pairs = [
        ("layers.0.attn.wq_a.weight", torch.zeros(32, 32)),
        ("layers.0.attn.wq_a.weight_scale_inv", torch.ones(1, 1)),
        ("layers.2.attn.compressor.wkv.weight", torch.zeros(32, 32)),
        ("layers.4.attn.compressor.wkv.weight", torch.zeros(32, 32)),
        ("layers.12.attn.compressor.wkv.weight", torch.zeros(32, 32)),
        ("layers.0.attn.wkv.weight", torch.zeros(32, 32)),
        ("layers.0.attn.wkv.weight_scale_inv", torch.ones(1, 1)),
        ("layers.2.attn.compressor.wgate.weight", torch.zeros(32, 32)),
    ]
    buckets = _collect_buckets(pairs, bucket_bytes=16, fusion_groups=groups)
    assert sum(len(b) for b in buckets) == len(pairs)

    for b in buckets:
        names = {n for n, _ in b}
        if "layers.0.attn.wq_a.weight" in names:
            assert "layers.0.attn.wkv.weight" in names
        if "layers.2.attn.compressor.wkv.weight" in names:
            assert "layers.2.attn.compressor.wgate.weight" in names


def test_build_deepseek_v4_fusion_groups_rejects_incomplete_wqa_wkv():
    hf_config = SimpleNamespace(
        text_config=SimpleNamespace(compress_ratios=[0, 0, 2, 2, 1, 1]),
    )
    groups = build_deepseek_v4_fusion_groups(hf_config)
    with pytest.raises(ValueError, match="fused parameter groups never completed"):
        _collect_buckets(
            [("layers.0.attn.wq_a.weight", torch.zeros(32, 32))],
            bucket_bytes=1024,
            fusion_groups=groups,
        )


def test_fp8_config_weight_quantizer_option_b1():
    torch.manual_seed(0)
    fp8_cfg = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    quantizer = Fp8ConfigWeightQuantizer(
        fp8_cfg,
        model_types={"deepseek_v41"},
        sglang_dsv4_option_b1=True,
    )

    inputs = [
        ("head.weight", torch.randn(64, 64, dtype=torch.float32)),
        ("layers.0.attn.wq_a.weight", torch.randn(64, 64, dtype=torch.bfloat16)),
        ("layers.0.attn.wo_a.weight", torch.randn(64, 64, dtype=torch.bfloat16)),
        ("layers.0.attn.attn_sink", torch.randn(64, dtype=torch.float32)),
        ("layers.2.attn.compressor.wkv.weight", torch.randn(64, 64, dtype=torch.float32)),
        ("layers.0.ffn.shared_experts.w1.weight", torch.randn(64, 64, dtype=torch.bfloat16)),
        ("layers.0.ffn.experts.0.w1.weight", torch.randn(128, 128, dtype=torch.bfloat16)),
        ("layers.1.engram.wkv.weight", torch.randn(64, 64, dtype=torch.bfloat16)),
    ]
    out = dict(quantizer(inputs))

    assert out["head.weight"].dtype == torch.bfloat16
    assert out["layers.2.attn.compressor.wkv.weight"].dtype == torch.bfloat16
    assert out["layers.0.attn.wo_a.weight"].dtype == torch.bfloat16
    assert "layers.0.attn.wo_a.weight_scale_inv" not in out
    assert out["layers.0.attn.attn_sink"].dtype == torch.float32

    for key in (
        "layers.0.attn.wq_a",
        "layers.0.ffn.shared_experts.w1",
        "layers.1.engram.wkv",
    ):
        assert out[f"{key}.weight"].dtype == torch.float8_e4m3fn
        assert out[f"{key}.weight_scale_inv"].dtype == torch.float32
        assert tuple(out[f"{key}.weight_scale_inv"].shape) == (2, 2)

    assert out["layers.0.ffn.experts.0.w1.weight"].dtype == torch.float8_e4m3fn
    assert out["layers.0.ffn.experts.0.w1.weight_scale_inv"].dtype == torch.float32
    assert tuple(out["layers.0.ffn.experts.0.w1.weight_scale_inv"].shape) == (1, 1)


def test_set_default_sglang_quantization_backends_skips_moe_for_fp4_experts():
    engine_kwargs = {}
    set_default_sglang_quantization_backends(
        {"quant_method": "fp8", "expert_dtype": "fp4"},
        engine_kwargs,
    )
    assert engine_kwargs == {"fp8_gemm_runner_backend": "deep_gemm"}

    standard_kwargs = {}
    set_default_sglang_quantization_backends({"quant_method": "fp8"}, standard_kwargs)
    assert standard_kwargs == {"fp8_gemm_runner_backend": "deep_gemm", "moe_runner_backend": "deep_gemm"}


def test_async_http_server_adapter_weight_update_session_methods():
    adapter = AsyncHttpServerAdapter.__new__(AsyncHttpServerAdapter)
    adapter._make_async_request = AsyncMock(return_value={"success": True})

    asyncio.run(adapter.begin_weight_update())
    asyncio.run(adapter.end_weight_update())
    asyncio.run(adapter.check_weights(action="checksum", names=["model.norm.weight"]))

    assert [c.args for c in adapter._make_async_request.call_args_list] == [
        ("begin_weight_update", {"selector": "all"}),
        ("end_weight_update", {}),
        (
            "weights_checker",
            {
                "action": "checksum",
                "allow_quant_error": False,
                "skip_tensor_list": None,
                "names": ["model.norm.weight"],
            },
        ),
    ]


def test_automodel_build_checkpointer_uses_torch_save_by_default():
    from types import SimpleNamespace

    from nemo_automodel.components.checkpoint._backports.filesystem import SerializationFormat
    from nemo_automodel.components.checkpoint.config import SaveConsolidatedMode
    from verl.trainer.config import CheckpointConfig
    from verl.workers.engine.automodel.transformer_impl import AutomodelEngine

    dummy = AutomodelEngine.__new__(AutomodelEngine)
    dummy.model_config = SimpleNamespace(path="/tmp/fake-model")
    dummy.checkpoint_config = CheckpointConfig(save_contents=["model", "optimizer", "extra"])
    dummy.module = SimpleNamespace()
    dummy.device_mesh = SimpleNamespace(mesh_dim_names=("dp",), get_local_rank=lambda *a, **k: 0)
    dummy.moe_mesh = None

    # Mock rank/checkpointer mesh helpers via monkeypatching in local scope
    import verl.workers.engine.automodel.transformer_impl as ti

    orig_dp, orig_tp, orig_pp = ti.get_dp_rank, ti.get_tp_rank, ti.get_pp_rank
    orig_cp = ti.Checkpointer
    captured = {}

    class FakeCheckpointer:
        def __init__(self, config, **kwargs):
            captured["config"] = config
            captured["kwargs"] = kwargs

    try:
        ti.get_dp_rank = lambda *a, **k: 0
        ti.get_tp_rank = lambda *a, **k: 0
        ti.get_pp_rank = lambda *a, **k: 0
        ti.Checkpointer = FakeCheckpointer

        dummy._build_checkpointer()
        cfg = captured["config"]
        assert cfg.model_save_format == SerializationFormat.TORCH_SAVE
        assert cfg.save_consolidated == SaveConsolidatedMode.FALSE
        assert cfg.is_peft is False

        dummy.checkpoint_config = CheckpointConfig(save_contents=["model", "optimizer", "extra", "hf_model"])
        dummy._build_checkpointer()
        cfg_hf = captured["config"]
        assert cfg_hf.model_save_format == SerializationFormat.SAFETENSORS
        assert cfg_hf.save_consolidated == SaveConsolidatedMode.EVERY
    finally:
        ti.get_dp_rank, ti.get_tp_rank, ti.get_pp_rank = orig_dp, orig_tp, orig_pp
        ti.Checkpointer = orig_cp


def test_automodel_cp_src_rank_and_routed_experts_shard():
    from types import SimpleNamespace

    from verl.workers.engine.automodel.transformer_impl import AutomodelEngine, AutomodelEngineWithLMHead

    class FakeAxis:
        def __init__(self, sz: int, rank: int):
            self._sz = sz
            self._rank = rank

        def size(self):
            return self._sz

        def get_local_rank(self):
            return self._rank

    class FakeMesh:
        def __init__(self, axes: dict[str, tuple[int, int]]):
            self._axes = {k: FakeAxis(v[0], v[1]) for k, v in axes.items()}
            self.mesh_dim_names = tuple(axes.keys())

        def __getitem__(self, key):
            return self._axes[key]

        def get_local_rank(self, key):
            return self._axes[key].get_local_rank()

    e = AutomodelEngine.__new__(AutomodelEngine)
    e.device_mesh = FakeMesh({"dp": (2, 0), "cp": (2, 0)})
    assert e._get_cp_size() == 2
    assert e.is_mp_src_rank_with_outputs() is True

    e.device_mesh = FakeMesh({"dp": (2, 0), "cp": (2, 1)})
    assert e.is_mp_src_rank_with_outputs() is False

    # Check _shard_routed_experts_for_cp padding & contiguous slicing for cp_size=4
    w = AutomodelEngineWithLMHead.__new__(AutomodelEngineWithLMHead)
    targets = torch.arange(10 * 2 * 3, dtype=torch.int64).reshape(10, 2, 3)
    s0 = w._shard_routed_experts_for_cp(targets, seq_dim=0, cp_size=4, cp_rank=0, pad_multiple=2)
    s3 = w._shard_routed_experts_for_cp(targets, seq_dim=0, cp_size=4, cp_rank=3, pad_multiple=2)
    # 10 padded to multiple of 4 * 2 = 8 -> 16 -> 4 tokens per rank
    assert tuple(s0.shape) == (4, 2, 3)
    assert tuple(s3.shape) == (4, 2, 3)
    assert torch.equal(s0, targets[:4])
    assert torch.equal(s3[:2], torch.zeros((2, 2, 3), dtype=torch.int64))
    assert torch.equal(s3[2:], torch.zeros((2, 2, 3), dtype=torch.int64))
