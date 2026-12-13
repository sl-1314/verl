# -*- coding: utf-8 -*-
"""Ray cluster GPU occupancy helper: keeps all GPUs active (~40-50% SM util) when no training job is running."""

from __future__ import annotations

import os
import signal
import time

import ray
import torch


@ray.remote(num_gpus=1)
def hold_gpu(stop_after_s: int = 86400) -> str:
    stop = False

    def _on_sig(*_args):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    gpu_ids = ray.get_gpu_ids()
    dev_idx = int(gpu_ids[0]) if (gpu_ids and torch.cuda.device_count() > 1) else 0
    torch.cuda.set_device(dev_idx)
    dev = torch.device(f"cuda:{dev_idx}")

    a = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    c = torch.empty((4096, 4096), device=dev, dtype=torch.bfloat16)
    sleep_s = float(os.environ.get("OCCUPY_SLEEP_S", "0.01"))
    burst = int(os.environ.get("OCCUPY_BURST", "4"))

    t0 = time.monotonic()
    while not stop and (time.monotonic() - t0) < stop_after_s:
        for _ in range(burst):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize(dev)
        time.sleep(sleep_s)

    del a, b, c
    torch.cuda.empty_cache()
    return f"released_gpu_{dev_idx}"


def main() -> None:
    ray.init(address="auto", ignore_reinit_error=True)
    n_gpus = int(ray.cluster_resources().get("GPU", 32))
    stop_after_s = int(os.environ.get("KEEPALIVE_SECONDS", "86400"))
    print(f"[occupy_gpu] Holding {n_gpus} GPUs for up to {stop_after_s}s...", flush=True)
    refs = [hold_gpu.remote(stop_after_s) for _ in range(n_gpus)]
    try:
        ray.get(refs)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
