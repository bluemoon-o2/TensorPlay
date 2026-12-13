"""Two spawned, time-bounded workers with an isolated rendezvous store."""

import os
import time
from datetime import timedelta
from multiprocessing.connection import wait

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.multiprocessing as mp


def _worker(rank, backend, path, body, args):
    device = rank if backend == "nccl" else 0
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(device), WORLD_SIZE="2")
    tp.cuda.set_device(device)
    dist.init_process_group(
        backend=backend,
        store=dist.FileStore(path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        body(rank, *args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_workers(tmp_path, body, *args, backend="nccl", timeout=100):
    """Run on separate GPUs for NCCL or share one GPU with a Gloo control group."""
    ctx = mp.get_context("spawn")
    processes = []
    try:
        for rank in range(2):
            process = ctx.Process(
                target=_worker,
                args=(rank, backend, str(tmp_path / "store"), body, args),
            )
            process.start()
            processes.append(process)
        remaining = {process.sentinel: process for process in processes}
        deadline = time.monotonic() + timeout
        while remaining:
            ready = wait(remaining, timeout=max(0, deadline - time.monotonic()))
            assert ready, f"Timed out waiting for {body.__name__}"
            for sentinel in ready:
                process = remaining.pop(sentinel)
                process.join(5)
                assert process.exitcode == 0, (process.name, process.exitcode)
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(5)
