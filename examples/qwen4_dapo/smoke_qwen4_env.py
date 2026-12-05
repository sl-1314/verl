# -*- coding: utf-8 -*-
"""Cluster environment smoke test for Qwen4-35B-A3B SGLang+Automodel+verl (image 755003029)."""

from __future__ import annotations

import os
import platform
import socket
from pathlib import Path

import torch
import triton
import sgl_kernel
import deep_gemm
import deep_ep
from deep_ep import Buffer, HybridEPBuffer
import causal_conv1d
import flashinfer
import flash_attn.cute
import fla
import sglang
import nemo_automodel
import transformer_engine.pytorch
import verl
import math_verify
import tensorboard
from transformers import AutoTokenizer

print("=== qwen4-35b-dapo cluster smoke test ===")
print("hostname:", socket.gethostname())
print("python:", platform.python_version())
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count())
print("sglang:", sglang.__version__, "causal_conv1d:", causal_conv1d.__version__)
print("verl.__file__:", verl.__file__)
print("sglang.__file__:", sglang.__file__)
print("nemo_automodel.__file__:", nemo_automodel.__file__)

assert "/site-packages/verl/" not in os.path.abspath(verl.__file__), (
    f"Expected uploaded working_dir verl to shadow site-packages, got {verl.__file__}"
)

model_dir = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/deepsearch_files_xtssd/LLMbasemodels/huggingface.co/Qwen/Qwen4-35B-A3B")
train_pq = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen35_bi/data/dapo/dapo-math-17k-uniq.parquet")
val_pq = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen35_bi/data/dapo/aime-2024.parquet")

for p in (model_dir / "config.json", train_pq, val_pq):
    assert p.is_file(), f"Required DolphinFS artifact not visible: {p}"
    print("DolphinFS OK:", p)

tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
print("Tokenizer OK:", type(tok).__name__, "vocab=", len(tok), "HF_MODULES_CACHE=", os.environ.get("HF_MODULES_CACHE"))

import ray
if not ray.is_initialized():
    ray.init(address="auto", ignore_reinit_error=True)
res = ray.cluster_resources()
print("Ray cluster_resources:", res)
assert res.get("GPU", 0) >= 8, f"Expected >=8 GPUs in Ray cluster, got {res}"

print("SMOKE_QWEN4_ENV_OK")
