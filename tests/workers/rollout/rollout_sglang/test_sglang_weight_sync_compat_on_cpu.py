# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""CPU unit tests for SGLang >= 1.0.1 HTTP weight-sync compatibility (no published RuntimeContext)."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.utils import MultiprocessingSerializer

from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter, HttpServerAdapter
from verl.workers.rollout.sglang.sglang_rollout import ServerAdapter


def _make_tp_mesh(*, tp_size: int, local_rank: int):
    tp_mesh = MagicMock()
    tp_mesh.mesh.size.return_value = (tp_size,)
    tp_mesh.mesh.tolist.return_value = list(range(tp_size))
    tp_mesh.get_local_rank.return_value = local_rank
    tp_mesh.get_group.return_value = "fake_tp_group"
    return {"infer_tp": tp_mesh}


def _make_server_adapter(*, tp_size: int, pp_size: int, local_rank: int = 0, with_engine: bool = True):
    adapter = ServerAdapter.__new__(ServerAdapter)
    adapter.config = SimpleNamespace(
        tensor_model_parallel_size=tp_size,
        data_parallel_size=1,
        pipeline_model_parallel_size=pp_size,
        engine_kwargs={},
        disaggregation=None,
    )
    adapter.model_config = SimpleNamespace(
        local_path="/tmp/fake_model",
        trust_remote_code=False,
    )
    adapter._pd_role = None
    adapter._pd_server_index = None
    adapter._pd_tp_local_rank = None
    adapter._has_server = True
    adapter.replica_rank = 0
    adapter.rollout_rank = local_rank
    adapter.node_rank = 0
    adapter.device_mesh = _make_tp_mesh(tp_size=tp_size, local_rank=local_rank)
    if with_engine:
        engine = AsyncHttpServerAdapter(
            model_path="/tmp/fake_model",
            host="127.0.0.1",
            port=8000,
            launch_server=False,
            tp_size=tp_size,
            pp_size=pp_size,
        )
        engine.update_weights_from_tensor = AsyncMock(return_value={"success": True, "message": "ok"})
        adapter._engine = engine
    else:
        adapter._engine = None
    return adapter


class TestHttpServerAdapterSerialize:
    def test_serialize_tensors_per_rank_without_runtime_context(self):
        adapter = HttpServerAdapter(
            model_path="/tmp/fake_model",
            host="127.0.0.1",
            port=8000,
            launch_server=False,
            tp_size=2,
            pp_size=2,
        )
        payloads = adapter.serialize_tensors_per_rank([("w", torch.zeros(2))])
        assert len(payloads) == 4
        assert all(isinstance(p, bytes) for p in payloads)

    def test_serialize_tensors_per_rank_flattened_bucket_accepts_b64_and_bytes(self):
        adapter = AsyncHttpServerAdapter(
            model_path="/tmp/fake_model",
            host="127.0.0.1",
            port=8000,
            launch_server=False,
            tp_size=2,
            pp_size=1,
        )
        raw0 = MultiprocessingSerializer.serialize([("w", torch.zeros(2))])
        raw1 = MultiprocessingSerializer.serialize([("w", torch.ones(2))])
        b64_1 = base64.b64encode(raw1).decode("ascii")
        out = adapter.serialize_tensors_per_rank([raw0, b64_1], load_format="flattened_bucket")
        assert out == [raw0, raw1]

    @pytest.mark.asyncio
    async def test_async_adapter_handles_empty_or_none_serialized_tensors(self):
        adapter = AsyncHttpServerAdapter(
            model_path="/tmp/fake_model",
            host="127.0.0.1",
            port=8000,
            launch_server=False,
        )
        with patch.object(
            adapter, "_make_async_request", new_callable=AsyncMock, return_value={"success": True}
        ) as req:
            await adapter.update_weights_from_tensor(
                UpdateWeightsFromTensorReqInput(serialized_named_tensors=None, load_format=None, flush_cache=False)
            )
            req.assert_awaited_once_with(
                "update_weights_from_tensor",
                {"serialized_named_tensors": [], "load_format": None, "flush_cache": False},
            )


class TestServerAdapterWeightSyncCompat:
    def test_dispatch_serialized_tensor_bucket_world_rank_order_tp2_pp2(self):
        adapter = _make_server_adapter(tp_size=2, pp_size=2, local_rank=0)

        def fake_gather(obj, object_gather_list, dst, group):
            assert dst == 0
            [(name, rank0_copies)] = obj
            assert len(rank0_copies) == 2
            rank1_copies = [MultiprocessingSerializer.serialize(torch.ones(2)) for _ in range(2)]
            object_gather_list[:] = [obj, [(name, rank1_copies)]]

        with (
            patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
            patch("torch.distributed.gather_object", side_effect=fake_gather),
        ):
            asyncio.run(
                adapter._dispatch_serialized_tensor_bucket(
                    [("w", torch.zeros(2))],
                    load_format=None,
                )
            )

        req = adapter._engine.update_weights_from_tensor.call_args.args[0]
        assert len(req.serialized_named_tensors) == 4
        [(name, handles)] = MultiprocessingSerializer.deserialize(req.serialized_named_tensors[3])
        assert name == "w"
        # World-rank order: pp0(tp0, tp1), pp1(tp0, tp1) -> [0, 1, 0, 1]
        assert [MultiprocessingSerializer.deserialize(v)[0].item() for v in handles.values] == [0.0, 1.0, 0.0, 1.0]

    def test_dispatch_serialized_tensor_bucket_non_leader_skips_http(self):
        adapter = _make_server_adapter(tp_size=2, pp_size=1, local_rank=1, with_engine=False)
        called = {}

        def fake_gather(obj, object_gather_list, dst, group):
            called["gather"] = (dst, object_gather_list)

        with (
            patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
            patch("torch.distributed.gather_object", side_effect=fake_gather),
        ):
            asyncio.run(adapter._dispatch_serialized_tensor_bucket([("w", torch.zeros(2))]))

        assert called["gather"] == (0, None)

    def test_delta_flush_uses_world_rank_payload_count(self):
        from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN as DELTA_LOADER_FQN

        adapter = _make_server_adapter(tp_size=2, pp_size=2, local_rank=0)

        def fake_gather(obj, object_gather_list, dst, group):
            [(name, _)] = obj
            object_gather_list[:] = [
                obj,
                [(name, [MultiprocessingSerializer.serialize(torch.ones(2)) for _ in range(2)])],
            ]

        with (
            patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
            patch("torch.distributed.gather_object", side_effect=fake_gather),
        ):
            asyncio.run(adapter._update_weights_delta_flush([("w", torch.zeros(2))], flush_cache=False))

        req = adapter._engine.update_weights_from_tensor.call_args.args[0]
        assert len(req.serialized_named_tensors) == 4
        assert req.load_format == DELTA_LOADER_FQN
        assert req.flush_cache is False

    def test_wrap_lora_params_emits_tp_times_pp_payloads(self):
        adapter = _make_server_adapter(tp_size=2, pp_size=2, local_rank=0)
        peft_cfg = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}
        _, payloads = adapter.wrap_lora_params(peft_cfg, [("lora_A.weight", torch.zeros(2))])
        assert len(payloads) == 4

        adapter._engine = None
        _, fallback_payloads = adapter.wrap_lora_params(peft_cfg, [("lora_A.weight", torch.zeros(2))])
        assert len(fallback_payloads) == 4

    def test_resolve_server_parallel_size_pd_and_engine_kwargs(self):
        adapter = _make_server_adapter(tp_size=4, pp_size=1, local_rank=0, with_engine=False)
        adapter.config.engine_kwargs = {"sglang": {"pp_size": 2}}
        adapter._pd_role = "decode"
        adapter.config.disaggregation = SimpleNamespace(decode_tensor_model_parallel_size=2)
        assert adapter._resolve_server_parallel_size() == (2, 2)
