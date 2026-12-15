"""Scalar names and validation shared across kernel backends."""

import pytest

import tensorplay as tp


DEVICES = ["cpu", "meta"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype, name", [
    (tp.uint8, "Byte"),
    (tp.int8, "Char"),
    (tp.int64, "Long"),
    (tp.float8_e4m3fn, "Float8_e4m3fn"),
])
def test_uniform_reports_scalar_kind_even_for_empty_tensors(device, dtype, name):
    dest = tp.empty(0, device=device, dtype=dtype)
    with pytest.raises(NotImplementedError, match=f"\"check_uniform_bounds\" not implemented for '{name}'"):
        dest.uniform_()


@pytest.mark.parametrize("device", DEVICES)
def test_uniform_range_diagnostics(device):
    dest = tp.empty(3, device=device, dtype=tp.float16)
    with pytest.raises(RuntimeError, match="from is out of bounds for float16"):
        dest.uniform_(-65505, 0)
    with pytest.raises(RuntimeError, match="to is out of bounds for float16"):
        dest.uniform_(0, 65505)
    with pytest.raises(RuntimeError, match="to-from <= std::numeric_limits<Half>"):
        dest.uniform_(-65504, 65504)
    assert dest.uniform_(0.5, 0.5) is dest
    if device != "meta":
        assert dest.tolist() == [0.5] * 3


@pytest.mark.parametrize("device", DEVICES)
def test_complex_uniform_preserves_destination(device):
    dest = tp.empty(2, 3, device=device, dtype=tp.complex64).transpose(0, 1)
    assert dest.uniform_(0.25, 0.25) is dest
    assert tuple(dest.shape) == (3, 2)
    if device != "meta":
        assert tp.view_as_real(dest).eq(0.25).all().item()


@pytest.mark.parametrize("device", DEVICES)
def test_isclose_reports_both_scalar_kinds(device):
    left = tp.empty(1, device=device, dtype=tp.float32)
    right = tp.empty(1, device=device, dtype=tp.float64)
    with pytest.raises(RuntimeError, match="Float did not match Double"):
        tp.isclose(left, right)
