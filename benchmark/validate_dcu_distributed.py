#!/usr/bin/env python3
"""Collective communication acceptance for the Hygon DCU (RCCL + Gloo) backend.

Exercises two process-group backends:
* **gloo** over TCP across two or more CPU processes (verifies TCPStore
  rendezvous, collective dispatch, and multi-rank reduction semantics).
* **nccl** (backed by DTK RCCL 2.22.x) on Hygon DCU devices.  On a 1-DCU
  compute allocation, ``--rccl-world-size 1`` runs single-rank communicator
  initialization, stream binding, FP32/FP16/BF16 collectives, and sub-group
  creation (``new_group`` / ``ncclCommSplit``).  On multi-DCU nodes, pass
  ``--rccl-world-size N`` to validate true multi-rank RCCL collectives.

    python3 benchmark/validate_dcu_distributed.py
    python3 benchmark/validate_dcu_distributed.py --device dcu
    python3 benchmark/validate_dcu_distributed.py --rccl-world-size 2

The exit status is non-zero when any case fails.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile

import numpy as np

import tensorplay as tp

TOL = {
    tp.float32: 1e-06,
    tp.float16: 1e-03,
    tp.bfloat16: 8e-03,
}


def check(
    failures: list[int], name: str, err: float, tol: float, note: str = ""
) -> None:
    ok = err <= tol
    if not ok:
        failures.append(1)
    verdict = "ok" if ok else "FAIL"
    print(f"{name:<38} {err:>10.3e}  tol {tol:<9.1e} {verdict:<5} {note}", flush=True)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def tensor_of(values, dtype, device):
    return tp.tensor(np.asarray(values, dtype=np.float32), dtype=dtype, device=device)


def max_abs_error(tensor, expected) -> float:
    value = tensor.cpu()
    if value.dtype == tp.bfloat16:
        value = value.float()
    return float(np.max(np.abs(value.numpy() - expected)))


# ---------------------------------------------------------------------------
# gloo: multi-process CPU collectives over TCPStore
# ---------------------------------------------------------------------------
def run_gloo_worker(rank: int, world_size: int, init_method: str) -> int:
    dist = tp.distributed
    failures: list[int] = []
    dist.init_process_group(
        backend="gloo", init_method=init_method, world_size=world_size, rank=rank
    )
    try:
        x = tensor_of(np.full((4, 5), rank + 1), tp.float32, "cpu")
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        want = world_size * (world_size + 1) / 2.0
        check(failures, f"gloo[{rank}] all_reduce sum", max_abs_error(x, want), TOL[tp.float32])

        x = tensor_of(np.full((3,), rank + 1), tp.float32, "cpu")
        dist.all_reduce(x, op=dist.ReduceOp.MAX)
        check(failures, f"gloo[{rank}] all_reduce max", max_abs_error(x, world_size), TOL[tp.float32])

        b = tensor_of(np.arange(6) if rank == 0 else np.zeros(6), tp.float32, "cpu")
        dist.broadcast(b, src=0)
        check(
            failures,
            f"gloo[{rank}] broadcast",
            max_abs_error(b, np.arange(6, dtype=np.float32)),
            TOL[tp.float32],
        )

        outs = [tensor_of(np.zeros(2), tp.float32, "cpu") for _ in range(world_size)]
        dist.all_gather(outs, tensor_of(np.full((2,), rank), tp.float32, "cpu"))
        got = np.concatenate([o.numpy().reshape(-1) for o in outs])
        want_ag = np.repeat(np.arange(world_size, dtype=np.float32), 2)
        check(
            failures,
            f"gloo[{rank}] all_gather",
            float(np.max(np.abs(got - want_ag))),
            TOL[tp.float32],
        )

        inputs = [tensor_of(np.full((2,), rank + i), tp.float32, "cpu") for i in range(world_size)]
        out = tensor_of(np.zeros(2), tp.float32, "cpu")
        dist.reduce_scatter(out, inputs, op=dist.ReduceOp.SUM)
        want_rs = world_size * rank + world_size * (world_size - 1) / 2.0
        check(failures, f"gloo[{rank}] reduce_scatter", max_abs_error(out, want_rs), TOL[tp.float32])

        dist.barrier()
    finally:
        dist.destroy_process_group()
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# rccl: device collectives (single-rank or multi-rank)
# ---------------------------------------------------------------------------
def run_rccl_worker(rank: int, world_size: int, init_method: str, device_base: str) -> int:
    dist = tp.distributed
    failures: list[int] = []
    if not dist.is_nccl_available():
        print("rccl: build has no RCCL/NCCL collective support", flush=True)
        return 1
    if not tp.cuda.is_available():
        print("rccl: no DCU device present", flush=True)
        return 1

    dev_idx = rank % tp.cuda.device_count()
    tp.cuda.set_device(dev_idx)
    device = f"{device_base}:{dev_idx}" if ":" not in device_base else device_base

    dist.init_process_group(
        backend="nccl", init_method=init_method, world_size=world_size, rank=rank
    )
    try:
        print(
            f"rccl[{rank}]: backend={dist.get_backend()} world={dist.get_world_size()} dev={device}",
            flush=True,
        )
        sum_expected = world_size * (world_size + 1) / 2.0
        for dtype, tol in TOL.items():
            x = tensor_of(np.full((16, 16), rank + 1.0), dtype, device)
            dist.all_reduce(x, op=dist.ReduceOp.SUM)
            check(failures, f"rccl[{rank}] all_reduce sum {dtype}", max_abs_error(x, sum_expected), tol)

        if hasattr(dist.ReduceOp, "AVG"):
            x = tensor_of(np.full((8, 8), rank + 1.0), tp.float32, device)
            dist.all_reduce(x, op=dist.ReduceOp.AVG)
            avg_expected = (world_size + 1) / 2.0
            check(failures, f"rccl[{rank}] all_reduce avg f32", max_abs_error(x, avg_expected), TOL[tp.float32])

        x = tensor_of(np.full((16,), rank + 1.0), tp.float32, device)
        dist.all_reduce(x, op=dist.ReduceOp.MAX)
        check(failures, f"rccl[{rank}] all_reduce max", max_abs_error(x, float(world_size)), TOL[tp.float32])

        b = tensor_of(np.linspace(0.0, 1.0, 8) if rank == 0 else np.zeros(8), tp.float32, device)
        dist.broadcast(b, src=0)
        check(
            failures,
            f"rccl[{rank}] broadcast",
            max_abs_error(b, np.linspace(0.0, 1.0, 8, dtype=np.float32)),
            TOL[tp.float32],
        )

        outs = [tensor_of(np.zeros(4), tp.float32, device) for _ in range(world_size)]
        dist.all_gather(outs, tensor_of(np.full((4,), rank + 1.0), tp.float32, device))
        got_ag = np.concatenate([o.cpu().numpy().reshape(-1) for o in outs])
        want_ag = np.repeat(np.arange(1, world_size + 1, dtype=np.float32), 4)
        check(
            failures,
            f"rccl[{rank}] all_gather",
            float(np.max(np.abs(got_ag - want_ag))),
            TOL[tp.float32],
        )

        sends = [tensor_of(np.full((4,), rank + i + 1.0), tp.float32, device) for i in range(world_size)]
        recv = tensor_of(np.zeros(4), tp.float32, device)
        dist.reduce_scatter(recv, sends, op=dist.ReduceOp.SUM)
        want_rs = world_size * (rank + 1.0) + world_size * (world_size - 1) / 2.0
        check(failures, f"rccl[{rank}] reduce_scatter", max_abs_error(recv, want_rs), TOL[tp.float32])

        a2a_in = tensor_of(np.arange(4 * world_size), tp.float32, device)
        a2a_out = tensor_of(np.zeros(4 * world_size), tp.float32, device)
        dist.all_to_all_single(a2a_out, a2a_in)
        want_a2a = np.tile(np.arange(rank * 4, (rank + 1) * 4, dtype=np.float32), world_size)
        check(failures, f"rccl[{rank}] all_to_all_single", max_abs_error(a2a_out, want_a2a), TOL[tp.float32])

        # Sub-group creation exercises communicator splitting when supported
        sub_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        sub_x = tensor_of(np.full((4,), rank + 1.0), tp.bfloat16, device)
        dist.all_reduce(sub_x, op=dist.ReduceOp.SUM, group=sub_pg)
        check(
            failures,
            f"rccl[{rank}] subgroup bf16 all_reduce",
            max_abs_error(sub_x, sum_expected),
            TOL[tp.bfloat16],
        )

        dist.barrier()
    finally:
        dist.destroy_process_group()
    return 1 if failures else 0


def spawn_workers(worker_kind: str, world_size: int, device: str) -> int:
    init_method = f"tcp://127.0.0.1:{free_port()}"
    print(f"{worker_kind}: {world_size} process(es), {init_method}", flush=True)
    procs = []
    for rank in range(world_size):
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--worker",
                    worker_kind,
                    "--rank",
                    str(rank),
                    "--world-size",
                    str(world_size),
                    "--init-method",
                    init_method,
                    "--device",
                    device,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    failed = 0
    for rank, proc in enumerate(procs):
        try:
            output, _ = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            output = (output or "") + "\ntimed out\n"
        for line in (output or "").splitlines():
            print(f"  r{rank} | {line}", flush=True)
        if proc.returncode != 0:
            failed += 1
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloo-world-size", type=int, default=2)
    parser.add_argument("--rccl-world-size", type=int, default=1)
    parser.add_argument("--skip-gloo", action="store_true")
    parser.add_argument("--skip-rccl", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--worker", choices=["gloo", "rccl"], help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--world-size", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--init-method", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    dev = (
        ("dcu" if (hasattr(tp, "dcu") and tp.dcu.is_available()) else "cuda")
        if args.device == "auto"
        else args.device
    )

    if args.worker == "gloo":
        return run_gloo_worker(args.rank, args.world_size, args.init_method)
    if args.worker == "rccl":
        return run_rccl_worker(args.rank, args.world_size, args.init_method, dev)

    failed = 0
    if not args.skip_gloo:
        if args.gloo_world_size < 2:
            print("gloo: world size must be at least 2")
            return 1
        failed += spawn_workers("gloo", args.gloo_world_size, dev)
    if not args.skip_rccl:
        if args.rccl_world_size == 1:
            with tempfile.TemporaryDirectory() as tmp:
                init_method = "file://" + os.path.join(tmp, "rccl_store")
                failed += run_rccl_worker(0, 1, init_method, dev)
        else:
            failed += spawn_workers("rccl", args.rccl_world_size, dev)

    if failed:
        print(f"\n{failed} collective group(s) failed")
        return 1
    print("\nall DCU collective cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
