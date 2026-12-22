"""Two-rank FSDP and DTensor coverage for composable quantized weights."""

import multiprocessing as mp
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import tensorplay as tp
from tensorplay import nn
from tensorplay.nn import functional as F
from tensorplay.ao.quantization import (
    BinaryTensor,
    Float8Tensor,
    Int2Tensor,
    Int4Tensor,
    Int8Tensor,
    IntxTensor,
)

N = 50
K = 128


def _build(format_name, weight):
    if format_name == "int4":
        return Int4Tensor.from_float(weight, 128)
    if format_name == "int8":
        return Int8Tensor.from_float(weight)
    if format_name == "int8_dynamic":
        return Int8Tensor.from_float(weight, dynamic_activation=True)
    if format_name == "int2":
        return Int2Tensor.from_float(weight, 128)
    if format_name == "binary":
        return BinaryTensor.from_float(weight)
    if format_name == "intx":
        return IntxTensor.from_float(weight, 4, 128)
    if format_name == "float8":
        return Float8Tensor.from_float(weight)
    if format_name == "float8_dynamic":
        return Float8Tensor.from_float(weight, dynamic_activation=True)
    raise AssertionError(format_name)


FORMATS = [
    "int4",
    "int8",
    "int8_dynamic",
    "int2",
    "binary",
    "intx",
    "float8",
    "float8_dynamic",
]


def _init(rank, size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    tp.distributed.init_process_group(
        "gloo", init_method="env://", rank=rank, world_size=size
    )


def _free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _spawn(target, world_size, port):
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=target, args=(rank, world_size, port))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    codes = [process.join(timeout=120) or process.exitcode for process in processes]
    assert codes == [0] * world_size, codes


class _WrapperModule(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = weight
        self.bias = nn.Parameter(bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def _fsdp_body(rank, size, port):
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import DeviceMesh
    from tensorplay.distributed.fsdp import fully_shard

    _init(rank, size, port)
    try:
        mesh = DeviceMesh("cpu", list(range(size)))
        tp.manual_seed(42)
        dense = tp.randn(N, K)
        x = tp.randn(3, K)
        for format_name in FORMATS:
            q = _build(format_name, dense)
            full_payload = q.payload_nbytes
            module = _WrapperModule(q, tp.randn(N))
            with tp.no_grad():
                expected = module(x)
            fully_shard(module, mesh=mesh)
            assert type(module.weight) is type(q)
            assert module.weight.shape[0] <= (N + size - 1) // size
            assert module.weight.payload_nbytes <= full_payload
            with tp.no_grad():
                actual = module(x)
            tolerance = 1.0 if q.dynamic_activation else 0.02
            assert (actual - expected).abs().max().item() < tolerance
            assert type(module.weight) is type(q)
            with tp.no_grad():
                repeated = module(x)
            assert (repeated - expected).abs().max().item() < tolerance
    finally:
        dist.destroy_process_group()


def _dtensor_body(rank, size, port):
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import DeviceMesh
    from tensorplay.distributed.tensor import DTensor, Shard

    _init(rank, size, port)
    try:
        mesh = DeviceMesh("cpu", list(range(size)))
        tp.manual_seed(43)
        dense = tp.randn(64, K)
        x = tp.randn(3, K)
        rows = 64 // size
        for format_name in FORMATS:
            q = _build(format_name, dense)
            local = q.narrow(0, rank * rows, rows)
            distributed = DTensor.from_local(
                local,
                mesh,
                [Shard(0)],
                shape=(64, K),
                stride=(K, 1),
            )
            assert distributed.placements == (Shard(0),)
            output = F.linear(x, distributed)
            assert output.placements == (Shard(1),)
            expected = F.linear(x, q).narrow(-1, rank * rows, rows)
            tolerance = 1.0 if q.dynamic_activation else 0.02
            assert (output.to_local() - expected).abs().max().item() < tolerance
    finally:
        dist.destroy_process_group()


def test_two_rank_fsdp_quantized_weights():
    _spawn(_fsdp_body, 2, _free_port())


def test_two_rank_dtensor_quantized_weights():
    _spawn(_dtensor_body, 2, _free_port())
