import math
import numpy as np
import pytest
import tensorplay as tp


def _ref_fp8_e4m3fn_from_f32_scalar(val: float) -> int:
    t = tp.tensor([val], dtype=tp.float32).to(tp.float8_e4m3fn)
    return int(t.view(tp.uint8).item())


def _ref_fp8_e5m2_from_f32_scalar(val: float) -> int:
    t = tp.tensor([val], dtype=tp.float32).to(tp.float8_e5m2)
    return int(t.view(tp.uint8).item())


def test_fp8_e4m3fn_and_e5m2_lut_roundtrip_all_256_codes():
    codes = tp.arange(256, dtype=tp.uint8)
    for dt in (tp.float8_e4m3fn, tp.float8_e5m2):
        fp8 = codes.view(dt)
        as_f32 = fp8.to(tp.float32)
        assert as_f32.shape == (256,)
        for i in range(256):
            single = codes[i : i + 1].view(dt).to(tp.float32).item()
            vec_val = as_f32[i].item()
            if math.isnan(single):
                assert math.isnan(vec_val), f"dtype={dt} code={i}: expected NaN, got {vec_val}"
            else:
                assert vec_val == single, f"dtype={dt} code={i}: vec={vec_val} != scalar={single}"
                assert math.copysign(1.0, vec_val) == math.copysign(1.0, single)


@pytest.mark.parametrize("dt,scalar_fn", [
    (tp.float8_e4m3fn, _ref_fp8_e4m3fn_from_f32_scalar),
    (tp.float8_e5m2, _ref_fp8_e5m2_from_f32_scalar),
])
@pytest.mark.parametrize("length", [1, 7, 8, 9, 15, 16, 31, 64, 513])
def test_fp32_to_fp8_vectorized_bit_exact(dt, scalar_fn, length):
    rng = np.random.default_rng(1234 + length)
    specials = np.array(
        [
            0.0, -0.0, 1e-10, -1e-10, 2.0**-16, -2.0**-16,
            2.0**-9, 2.0**-8, 2.0**-7, 2.0**-6, 1.5 * 2.0**-6,
            0.015625, 0.0234375, 0.03125, 0.125, 0.5, 1.0, 1.0625, 1.125,
            1.1875, 1.25, 1.5, 2.0, 3.5, 447.9, 448.0, 449.0, 464.0, 500.0,
            -448.0, -464.0, 57344.0, -57344.0, 61440.0, 65536.0, -65536.0,
            1e20, -1e20, float("inf"), float("-inf"), float("nan"),
        ],
        dtype=np.float32,
    )
    vals = np.empty((length,), dtype=np.float32)
    n_spec = min(length, len(specials))
    vals[:n_spec] = specials[:n_spec]
    if length > n_spec:
        vals[n_spec:] = rng.normal(0.0, 12.0, size=(length - n_spec,)).astype(np.float32)

    t = tp.from_numpy(vals)
    vec_bits = t.to(dt).view(tp.uint8).numpy()
    ref_bits = np.array([scalar_fn(float(v)) for v in vals], dtype=np.uint8)
    np.testing.assert_array_equal(vec_bits, ref_bits)


@pytest.mark.parametrize("dt_a,dt_b", [
    (tp.float8_e4m3fn, tp.float8_e4m3fn),
    (tp.float8_e5m2, tp.float8_e4m3fn),
    (tp.float8_e4m3fn, tp.float8_e5m2),
])
@pytest.mark.parametrize("layout", ["nn", "nt", "tn", "tt", "strided"])
def test_scaled_mm_cpu_tensorwise_layouts(dt_a, dt_b, layout):
    rng = np.random.default_rng(2026)
    M, K, N = 64, 96, 48
    a_f = tp.from_numpy(rng.normal(0.0, 1.5, (M, K)).astype(np.float32))
    b_f = tp.from_numpy(rng.normal(0.0, 1.5, (K, N)).astype(np.float32))
    sa = tp.tensor(0.025, dtype=tp.float32)
    sb = tp.tensor(0.04, dtype=tp.float32)

    a_q = (a_f / sa).clamp(-448.0, 448.0).to(dt_a)
    b_q = (b_f / sb).clamp(-448.0, 448.0).to(dt_b)

    if layout == "nt":
        b_in = b_q.t().contiguous().t()
        a_in = a_q
    elif layout == "tn":
        a_in = a_q.t().contiguous().t()
        b_in = b_q
    elif layout == "tt":
        a_in = a_q.t().contiguous().t()
        b_in = b_q.t().contiguous().t()
    elif layout == "strided":
        a_pad = tp.zeros((M * 2, K * 2), dtype=dt_a)
        a_pad[::2, ::2].copy_(a_q)
        a_in = a_pad[::2, ::2]
        b_in = b_q
    else:
        a_in = a_q
        b_in = b_q

    bias = tp.from_numpy(rng.normal(0.0, 0.2, (N,)).astype(np.float32))
    out = tp._scaled_mm(a_in, b_in, scale_a=sa, scale_b=sb, bias=bias, out_dtype=tp.float32)
    ref = (a_q.to(tp.float32) * sa) @ (b_q.to(tp.float32) * sb) + bias
    np.testing.assert_allclose(out.numpy(), ref.numpy(), rtol=1e-4, atol=1e-4)

    out_bf16 = tp._scaled_mm(a_in, b_in, scale_a=sa, scale_b=sb, out_dtype=tp.bfloat16)
    ref_nb = ((a_q.to(tp.float32) * sa) @ (b_q.to(tp.float32) * sb)).to(tp.bfloat16)
    np.testing.assert_allclose(out_bf16.to(tp.float32).numpy(), ref_nb.to(tp.float32).numpy(), rtol=2e-2, atol=2e-2)


def test_scaled_mm_cpu_rowwise_and_fp8_out():
    rng = np.random.default_rng(77)
    M, K, N = 32, 64, 48
    a_q = tp.from_numpy(rng.normal(0.0, 2.0, (M, K)).astype(np.float32)).to(tp.float8_e4m3fn)
    b_q = tp.from_numpy(rng.normal(0.0, 2.0, (N, K)).astype(np.float32)).to(tp.float8_e4m3fn)
    sa = tp.from_numpy(rng.uniform(0.01, 0.1, (M, 1)).astype(np.float32))
    sb = tp.from_numpy(rng.uniform(0.01, 0.1, (1, N)).astype(np.float32))

    out = tp._scaled_mm(a_q, b_q.t(), scale_a=sa, scale_b=sb, out_dtype=tp.float32)
    ref = (a_q.to(tp.float32) * sa) @ (b_q.to(tp.float32).t() * sb)
    np.testing.assert_allclose(out.numpy(), ref.numpy(), rtol=1e-4, atol=1e-4)

    sr = tp.tensor(0.5, dtype=tp.float32)
    sa1 = tp.tensor(0.05, dtype=tp.float32)
    sb1 = tp.tensor(0.05, dtype=tp.float32)
    out_fp8 = tp._scaled_mm(
        a_q, b_q.t(), scale_a=sa1, scale_b=sb1, scale_result=sr, out_dtype=tp.float8_e4m3fn
    )
    ref_fp8 = (((a_q.to(tp.float32) * sa1) @ (b_q.to(tp.float32) * sb1).t()) * sr).to(tp.float8_e4m3fn)
    np.testing.assert_allclose(
        out_fp8.to(tp.float32).numpy(), ref_fp8.to(tp.float32).numpy(), rtol=1e-3, atol=1e-3
    )
