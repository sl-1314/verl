# -*- coding: utf-8 -*-
"""Cluster container + GPU DeepGEMM FP8 smoke test for Qwen4-35B-A3B-FP8 (image 755003708)."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import socket
import sys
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
import nemo_automodel.components.moe.deep_gemm_fp8 as dgfp8
import transformer_engine.pytorch
import verl
import math_verify
import tensorboard
from transformers import AutoTokenizer

print("=== qwen4-35b-fp8-rl cluster smoke test ===")
print("hostname:", socket.gethostname())
print("python:", platform.python_version(), "prefix:", sys.prefix)
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count())
print("sglang:", sglang.__version__, "flashinfer:", flashinfer.__version__, "causal_conv1d:", causal_conv1d.__version__)
print("verl.__file__:", verl.__file__)
print("sglang.__file__:", sglang.__file__)
print("nemo_automodel.__file__:", nemo_automodel.__file__)

assert sys.version_info[:2] == (3, 12), sys.version
assert "/usr/local/lib/python3.12/dist-packages" in os.path.abspath(sglang.__file__), sglang.__file__
assert "/usr/local/lib/python3.12/dist-packages" in os.path.abspath(nemo_automodel.__file__), nemo_automodel.__file__
assert "/site-packages/verl/" not in os.path.abspath(verl.__file__), (
    f"Expected uploaded working_dir verl to shadow site-packages, got {verl.__file__}"
)
assert "/dist-packages/verl/" not in os.path.abspath(verl.__file__), (
    f"Expected uploaded working_dir verl to shadow dist-packages, got {verl.__file__}"
)

manifest = Path("/usr/local/share/qwen4/image-manifest.json")
assert manifest.is_file(), f"Missing image manifest: {manifest}"
print("Image manifest:", json.loads(manifest.read_text()))

# Live GPU DeepGEMM 128x128 FP8 grouped-GEMM + Triton requant smoke (on GPU if available in driver task)
if torch.cuda.is_available():
    dev = torch.device("cuda:0")
    E, M_per, K, N = 4, 128, 256, 256
    x = torch.randn(E * M_per, K, device=dev, dtype=torch.bfloat16)
    w_master = torch.randn(E, K, N, device=dev, dtype=torch.bfloat16) * 0.05
    w_fp8 = torch.empty((E, N, K), device=dev, dtype=torch.float8_e4m3fn)
    w_scale = torch.empty((E, N // 128, K // 128), device=dev, dtype=torch.float32)
    dgfp8.quantize_master_to_fp8_3d(w_master, w_fp8, w_scale)
    x_q, x_s = dgfp8.quantize_per_token_1x128(x)
    m_indices = torch.arange(E, device=dev, dtype=torch.int32).repeat_interleave(M_per)
    out = torch.empty((E * M_per, N), device=dev, dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous((x_q, x_s), (w_fp8, w_scale), out, m_indices, disable_ue8m0_cast=True)
    torch.cuda.synchronize()
    print("GPU DeepGEMM FP8 MoE smoke OK! out_norm=", float(out.float().norm().item()))

fp8_model_dir = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/models/Qwen4-35B-A3B-FP8")
bf16_model_dir = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/deepsearch_files_xtssd/LLMbasemodels/huggingface.co/Qwen/Qwen4-35B-A3B")
train_pq = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen35_bi/data/dapo/dapo-math-17k-uniq.parquet")
val_pq = Path("/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen4_dapo/data/aime-2024-30uniq.parquet")

for p in (fp8_model_dir / "config.json", bf16_model_dir / "config.json", train_pq, val_pq):
    assert p.is_file(), f"Required DolphinFS artifact not visible: {p}"
    print("DolphinFS OK:", p)

tok = AutoTokenizer.from_pretrained(str(fp8_model_dir), trust_remote_code=True)
print("Tokenizer OK:", type(tok).__name__, "vocab=", len(tok), "HF_MODULES_CACHE=", os.environ.get("HF_MODULES_CACHE"))

import ray
if not ray.is_initialized():
    ray.init(address="auto", ignore_reinit_error=True)
res = ray.cluster_resources()
print("Ray cluster_resources:", res)
assert res.get("GPU", 0) >= 8, f"Expected >=8 GPUs in Ray cluster, got {res}"

print("SMOKE_QWEN4_FP8_ENV_OK")
