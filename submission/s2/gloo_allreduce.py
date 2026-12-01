"""Bonus: torch.distributed (gloo backend on CPU) all-reduce benchmark vs ring formula 2(N-1)/N * S / B."""
from __future__ import annotations

import json
import os
import socket
import statistics
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world_size: int, port: int, num_floats: int, iters: int, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    t = torch.ones(num_floats, dtype=torch.float32)
    # warmup
    for _ in range(3):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        times.append(time.perf_counter() - t0)
    if rank == 0:
        q.put(statistics.median(times))
    dist.destroy_process_group()


def main():
    mp.set_start_method("spawn", force=True)
    # 16M floats = 64 MB tensor S
    num_floats = 16 * 1024 * 1024
    size_bytes = num_floats * 4
    results = {"tensor_bytes": size_bytes, "tensor_mb": size_bytes / (1024 * 1024), "runs": {}}
    for n in (2, 4):
        port = _free_port()
        q = mp.Queue()
        mp.spawn(_worker, args=(n, port, num_floats, 10, q), nprocs=n, join=True)
        med_s = q.get()
        ring_factor = 2 * (n - 1) / n
        effective_bw_gb_s = (ring_factor * size_bytes / med_s) / 1e9
        results["runs"][str(n)] = {
            "world_size": n,
            "median_s": round(med_s, 4),
            "ring_factor": ring_factor,
            "effective_bw_gb_s": round(effective_bw_gb_s, 3),
        }
        print(f"N={n}: median={med_s*1000:.2f} ms, ring_factor={ring_factor:.2f}, effective_B={effective_bw_gb_s:.2f} GB/s")
    os.makedirs("results/s2", exist_ok=True)
    with open("results/s2/gloo_allreduce.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
