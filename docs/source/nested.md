# tensorplay.nested

`tensorplay.nested` supports variable-length sequences without padding waste,
including **Nested Jagged Tensors (NJT)** backed by packed value buffers and
cumulative offset metadata (`layout=tensorplay.jagged`).

- Construct jagged nested tensors with
  {func}`~tensorplay.nested.nested_tensor_from_jagged`,
  {func}`~tensorplay.nested.nested_tensor(..., layout=tp.jagged)`, or
  {func}`~tensorplay.nested.as_nested_tensor(..., layout=tp.jagged)`.
- Jagged tensors support elementwise/reduction/linear/view operations,
  {func}`~tensorplay.nested.narrow`, {func}`~tensorplay.nested.masked_select`,
  padded conversion via {func}`~tensorplay.nested.to_padded_tensor`, and
  variable-length FlashAttention-2 (`scaled_dot_product_attention`) with full
  autograd support on CPU and CUDA.

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.nested.as_nested_tensor
    tensorplay.nested.masked_select
    tensorplay.nested.narrow
    tensorplay.nested.nested_tensor
    tensorplay.nested.nested_tensor_from_jagged
    tensorplay.nested.nested_to_padded_tensor
    tensorplay.nested.to_padded_tensor
```
