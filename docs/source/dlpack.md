# DLPack

[DLPack](https://dmlc.github.io/dlpack/) is a neutral, zero-copy exchange format for tensors.
It lets two different libraries hand a tensor back and forth without copying the data,
describing only the shape, strides, data type, and device. TensorPlay implements
**DLPack v1.0** (`DLManagedTensorVersioned`) through `tensorplay.from_dlpack`,
`tensorplay.to_dlpack`, and the `Tensor.__dlpack__` / `Tensor.__dlpack_device__`
exchange protocol.

```python
import tensorplay as tp

# a DLPack capsule is an opaque handle to a tensor
x = tp.ones(3, 4)
capsule = tp.to_dlpack(x)
y = tp.from_dlpack(capsule)   # wraps the same data, no copy
print(y.shape)                # (3, 4)
```

Key capabilities of the DLPack v1.0 implementation:

- **Versioned exchange & flags**: supports `DLManagedTensorVersioned` capsules
  alongside legacy `DLManagedTensor` capsules, propagating read-only and copy
  metadata flags (`DLPACK_FLAG_BITMASK_READ_ONLY`, `DLPACK_FLAG_BITMASK_IS_COPIED`).
- **Low-precision & modern dtypes**: exchanges IEEE float, bfloat16, complex,
  integer, boolean, and **FP8** data types (`float8_e4m3fn`, `float8_e5m2`, and
  related DLPack v1.0 FP8 type codes).
- **Stream synchronization**: `Tensor.__dlpack__(stream=...)` synchronizes
  device streams across producer and consumer boundaries without forcing a
  full host sync.

`tensorplay.from_dlpack` wraps data owned by another library, and `tensorplay.to_dlpack`
hands ours out in the same format. Because the data is shared rather than copied, both ends
must respect the tensor's lifetime and the device contract — the capsule owns the underlying
memory and the two sides agree on when it is valid.

```{eval-rst}
.. autosummary::
    :nosignatures:

    tensorplay.from_dlpack
    tensorplay.to_dlpack
```

## Where to go next

- [Tensors](tensorplay.md) — the tensor APIs `from_dlpack` and `to_dlpack` interoperate with.
- [NumPy interop](notes/serialization.md) — the other zero-copy conversion path.
