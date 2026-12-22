"""Composable quantized weight parameters across eager, compile and sharding."""

import copy
import io
import warnings

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.nn import functional as F
from tensorplay.ao.quantization import (
    BinaryTensor,
    BinaryWeightOnlyConfig,
    Float8DynamicActivationFloat8WeightInferenceConfig,
    Float8Tensor,
    Float8WeightOnlyInferenceConfig,
    Int2Tensor,
    Int2WeightOnlyConfig,
    Int4Tensor,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8Tensor,
    Int8WeightOnlyConfig,
    IntxTensor,
    IntxWeightOnlyConfig,
    QuantizedWeightTensor,
    quantize_,
)

N = 64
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


@pytest.fixture
def weight():
    tp.manual_seed(7)
    return tp.randn(N, K)


@pytest.fixture
def activation():
    tp.manual_seed(11)
    return tp.randn(3, K)


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_metadata_and_payload(format_name, weight):
    q = _build(format_name, weight)
    assert isinstance(q, nn.Parameter)
    assert isinstance(q, QuantizedWeightTensor)
    assert tuple(q.shape) == (N, K)
    assert q.dtype == weight.dtype
    assert q.device == weight.device
    assert q.ndim == 2 and q.dim() == 2
    assert q.numel() == N * K
    assert q.element_size() == 4
    assert q.stride() == (K, 1)
    assert q.is_contiguous()
    assert q.is_floating_point()
    assert not q.requires_grad
    assert q.payload_nbytes < q.dense_nbytes
    assert len(q.payload_tensors) >= 1
    dense = q.dequantize()
    assert tuple(dense.shape) == (N, K)
    assert dense.dtype == weight.dtype
    assert tp.isfinite(dense).all()
    assert (dense - weight).abs().mean().item() < 0.75


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_linear_and_matmul(format_name, weight, activation):
    q = _build(format_name, weight)
    bias = tp.randn(N)
    expected = F.linear(activation, q.dequantize(), bias)
    actual = F.linear(activation, q, bias)
    tolerance = 1.0 if q.dynamic_activation else 0.05
    assert (actual - expected).abs().max().item() < tolerance
    assert tp.isfinite(actual).all()

    batched = tp.randn(2, 4, K)
    batched_out = F.linear(batched, q)
    batched_ref = F.linear(batched, q.dequantize())
    assert tuple(batched_out.shape) == (2, 4, N)
    assert (batched_out - batched_ref).abs().max().item() < tolerance

    matmul_out = tp.matmul(activation, q.t())
    assert tuple(matmul_out.shape) == (3, N)
    assert (matmul_out - F.linear(activation, q)).abs().max().item() < tolerance

    right = tp.randn(K, 5)
    product = tp.matmul(q, right)
    assert tuple(product.shape) == (N, 5)
    assert (product - tp.matmul(q.dequantize(), right)).abs().max().item() < 1e-3

    addmm_bias = tp.randn(3, N)
    addmm_out = tp.addmm(addmm_bias, activation, q.t())
    assert (addmm_out - (addmm_bias + F.linear(activation, q))).abs().max().item() < tolerance


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_transforms(format_name, weight):
    q = _build(format_name, weight)
    dense = q.dequantize()

    clone = q.clone()
    assert type(clone) is type(q)
    assert tuple(clone.shape) == (N, K)
    assert (clone.dequantize() - dense).abs().max().item() == 0.0
    assert q.detach().__class__ is type(q)
    assert (q.detach().dequantize() - dense).abs().max().item() == 0.0

    half = q.to(tp.float16)
    assert type(half) is type(q) and half.dtype == tp.float16
    assert (half.dequantize() - dense).abs().max().item() < 0.05
    positional = q.to(None, tp.float16, False)
    assert positional.dtype == tp.float16
    assert q.contiguous().__class__ is type(q)

    viewed = q.view(K, N)
    assert tuple(viewed.shape) == (K, N)
    assert (viewed.dequantize() - dense.reshape(K, N)).abs().max().item() == 0.0
    assert tuple(q.reshape(-1, 64).shape) == (128, 64)
    assert tuple(q.as_strided((K, N), (N, 1), 0).shape) == (K, N)

    transposed = q.t()
    assert tuple(transposed.shape) == (K, N)
    assert (transposed.dequantize() - dense.t()).abs().max().item() == 0.0
    assert q.T.__class__ is type(q)
    assert (q.transpose(0, 1).dequantize() - dense.t()).abs().max().item() == 0.0
    assert tp.matmul(q, tp.randn(K, 4)).shape == (N, 4)

    sliced = q.narrow(0, 7, 19)
    assert type(sliced) is type(q)
    assert (sliced.dequantize() - dense[7:26]).abs().max().item() == 0.0
    assert tuple(q.slice(0, 2, 22).shape) == (20, K)
    assert tuple(q[2:22].shape) == (20, K)
    assert (q[2:22].dequantize() - dense[2:22]).abs().max().item() == 0.0
    parts = q.split(32, 0)
    assert len(parts) == 2
    assert (tp.cat(parts, 0).dequantize() - dense).abs().max().item() == 0.0
    assert (tp.cat(tensors=parts, dim=0).dequantize() - dense).abs().max().item() == 0.0
    chunks = q.chunk(2, 0)
    assert len(chunks) == 2
    assert (tp.cat(chunks, 0).dequantize() - dense).abs().max().item() == 0.0

    zeros = tp.zeros_like(q)
    assert tuple(zeros.shape) == (N, K) and zeros.dtype == q.dtype
    assert tuple(tp.empty_like(q).shape) == (N, K)
    assert tuple(q.new_zeros((2, 3)).shape) == (2, 3)
    assert tuple(q.new_empty((2, 3)).shape) == (2, 3)

    target = _build(format_name, tp.randn(N, K))
    target.copy_(q)
    assert (target.dequantize() - dense).abs().max().item() == 0.0
    copied = copy.deepcopy(q)
    assert type(copied) is type(q)
    assert (copied.dequantize() - dense).abs().max().item() == 0.0


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_flatten_and_pickle(format_name, weight):
    q = _build(format_name, weight)
    attrs, ctx = q.__tensor_flatten__()
    inner = {name: getattr(q, name) for name in attrs}
    rebuilt = type(q).__tensor_unflatten__(inner, ctx, tuple(q.shape), tuple(q.stride()))
    assert type(rebuilt) is type(q)
    assert (rebuilt.dequantize() - q.dequantize()).abs().max().item() == 0.0

    for weights_only in (False, True):
        buffer = io.BytesIO()
        tp.save(q, buffer)
        buffer.seek(0)
        if weights_only:
            loaded = tp.load(buffer, weights_only=True)
        else:
            loaded = tp.load(buffer, weights_only=False)
        assert type(loaded) is type(q)
        assert tuple(loaded.shape) == tuple(q.shape)
        assert (loaded.dequantize() - q.dequantize()).abs().max().item() == 0.0


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_fsdp_hooks_roundtrip(format_name, weight):
    q = _build(format_name, weight)
    payloads, metadata = q.fsdp_pre_all_gather(None)
    assert isinstance(payloads, tuple) and payloads
    rebuilt, inner = q.fsdp_post_all_gather(payloads, metadata, tp.float32)
    assert type(rebuilt) is type(q)
    assert (rebuilt.dequantize() - q.dequantize()).abs().max().item() == 0.0
    assert len(inner) == len(payloads)

    out = _build(format_name, tp.randn(N, K))
    updated, _ = q.fsdp_post_all_gather(payloads, metadata, tp.float32, out=out)
    assert updated is out
    assert (out.dequantize() - q.dequantize()).abs().max().item() == 0.0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires cuda")
@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_device_roundtrip(format_name, weight, activation):
    q = _build(format_name, weight)
    dense = q.dequantize()
    moved = q.to("cuda")
    assert type(moved) is type(q)
    assert moved.device.type == "cuda"
    assert (moved.dequantize().cpu() - dense).abs().max().item() < 0.05
    result = F.linear(activation.cuda(), moved)
    reference = F.linear(activation.cuda(), moved.dequantize())
    tolerance = 1.0 if moved.dynamic_activation else 0.05
    assert (result - reference).abs().max().item() < tolerance
    back = moved.to("cpu")
    assert back.device.type == "cpu"
    assert type(back) is type(q)
    assert (back.dequantize() - dense).abs().max().item() < 0.05


@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_compile(format_name, weight, activation):
    q = _build(format_name, weight)

    class Module(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = weight
            self.bias = nn.Parameter(tp.randn(N))

        def forward(self, x):
            return F.linear(x, self.weight, self.bias)

    module = Module(q)
    with tp.no_grad():
        expected = module(activation)
    tolerance = 1.0 if q.dynamic_activation else 0.02
    for backend in ("aot_eager", "stax"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compiled = tp.compile(module, backend=backend)
            with tp.no_grad():
                actual = compiled(activation)
        assert not any("Stax lowering failed" in str(item.message) for item in caught)
        assert (actual - expected).abs().max().item() < tolerance


def test_quantize_configs_keep_linear_and_use_subclass(weight):
    del weight
    configs = [
        ("int4", Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True)),
        ("int8", Int8WeightOnlyConfig()),
        ("int8_dynamic", Int8DynamicActivationInt8WeightConfig()),
        ("int2", Int2WeightOnlyConfig(groupsize=64, tensor_subclass=True)),
        ("binary", BinaryWeightOnlyConfig(tensor_subclass=True)),
        ("intx", IntxWeightOnlyConfig(bits=4, groupsize=64, tensor_subclass=True)),
        ("float8", Float8WeightOnlyInferenceConfig(tensor_subclass=True)),
        (
            "float8_dynamic",
            Float8DynamicActivationFloat8WeightInferenceConfig(tensor_subclass=True),
        ),
    ]
    expected_types = {
        "int4": Int4Tensor,
        "int8": Int8Tensor,
        "int8_dynamic": Int8Tensor,
        "int2": Int2Tensor,
        "binary": BinaryTensor,
        "intx": IntxTensor,
        "float8": Float8Tensor,
        "float8_dynamic": Float8Tensor,
    }
    for format_name, config in configs:
        tp.manual_seed(3)
        model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))
        x = tp.randn(2, 128)
        with tp.no_grad():
            before = model(x)
        quantize_(model, config)
        assert isinstance(model[0], nn.Linear)
        assert isinstance(model[0].weight, expected_types[format_name])
        assert isinstance(model[2].weight, expected_types[format_name])
        assert isinstance(model[0].weight, nn.Parameter)
        with tp.no_grad():
            after = model(x)
        assert tuple(after.shape) == tuple(before.shape)
        assert tp.isfinite(after).all()

        state = model.state_dict()
        fresh = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))
        quantize_(fresh, config)
        fresh.load_state_dict(state)
        with tp.no_grad():
            restored = fresh(x)
        assert (restored - after).abs().max().item() == 0.0

        buffer = io.BytesIO()
        tp.save(state, buffer)
        buffer.seek(0)
        loaded_state = tp.load(buffer, weights_only=True)
        assert isinstance(loaded_state["0.weight"], expected_types[format_name])

    old = nn.Linear(128, 64)
    old = quantize_(old, Int4WeightOnlyConfig(groupsize=64))
    assert type(old).__name__ == "WeightOnlyInt4Linear"


def test_quantized_weight_single_rank_fully_shard(tmp_path):
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import DeviceMesh
    from tensorplay.distributed.fsdp import fully_shard

    created_group = not dist.is_initialized()
    if created_group:
        store = dist.FileStore(str(tmp_path / "store"))
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{tmp_path / 'rendezvous'}",
            world_size=1,
            rank=0,
            store=store,
        )
    try:
        mesh = DeviceMesh("cpu", [0])
        tp.manual_seed(17)
        dense = tp.randn(N, K)
        x = tp.randn(2, K)
        for format_name in FORMATS:
            q = _build(format_name, dense)
            payload_bytes = q.payload_nbytes

            class Module(nn.Module):
                def __init__(self, weight):
                    super().__init__()
                    self.weight = weight
                    self.bias = nn.Parameter(tp.randn(N))

                def forward(self, value):
                    return F.linear(value, self.weight, self.bias)

            module = Module(q)
            with tp.no_grad():
                expected = module(x)
            fully_shard(module, mesh=mesh)
            assert type(module.weight) is type(q)
            assert module.weight.payload_nbytes == payload_bytes
            with tp.no_grad():
                actual = module(x)
            tolerance = 1.0 if q.dynamic_activation else 0.02
            assert (actual - expected).abs().max().item() < tolerance
            assert type(module.weight) is type(q)
            with tp.no_grad():
                repeated = module(x)
            assert (repeated - expected).abs().max().item() < tolerance
    finally:
        if created_group and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("format_name", FORMATS)
def test_quantized_weight_preserves_source_dtype(format_name, dtype):
    weight = tp.randn(N, K, dtype=dtype)
    q = _build(format_name, weight)
    assert q.dtype == dtype
    dense = q.dequantize()
    assert dense.dtype == dtype
    out = F.linear(tp.randn(2, K, dtype=dtype), q)
    assert out.dtype == dtype
    assert tuple(out.shape) == (2, N)
    assert tp.isfinite(out).all()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires cuda")
def test_large_cuda_fp8_quantization_covers_all_rows():
    # More elements than one 65535-block launch at 128 threads per block.
    n, k = 2050, 4096
    tp.manual_seed(23)
    weight = tp.randn(n, k, dtype=tp.bfloat16, device="cuda")
    q = Float8Tensor.from_float(weight)
    codes = q.qdata
    assert tp.isfinite(codes.float()).all()
    assert (codes.view(tp.uint8)[n - 1].to(tp.int32) != 0).any()
    dense = q.dequantize(tp.float32)
    assert tp.isfinite(dense).all()
    scale = q.scale.to(tp.float32)
    expected = weight.float().reshape(n, k // 128, 128)
    recovered = dense.reshape(n, k // 128, 128)
    error = (recovered - expected).abs() / (
        expected.abs().amax(dim=-1, keepdim=True) + 1e-8
    )
    assert error.mean().item() < 0.1
    assert scale.shape == (n, 1)
    raw = tp._C.dequantize_affine_float8(codes, q.scale, tp.float32)
    assert tp.isfinite(raw).all()
    assert (raw - dense).abs().max().item() <= 1e-4
