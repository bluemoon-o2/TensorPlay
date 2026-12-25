# tensorplay.testing

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.testing.FileCheck
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.testing.assert_allclose
    tensorplay.testing.assert_close
    tensorplay.testing.default_tolerances
    tensorplay.testing.get_tolerances
    tensorplay.testing.make_tensor
```

## Internal Test Infrastructure

Framework and operator tests under `test/` additionally build on
`tensorplay.testing._internal`:

- `common_methods_invocations.op_db`: **129 `OpInfo` definitions** covering
  unary, binary, reduction, linear algebra, neural-network / activation /
  normalization / SDPA / convolution / embedding, FFT, special, and
  view/indexing operators across CPU and CUDA (forward, reference comparison,
  and autograd).
- `common_parametrize` (`parametrize`, `instantiate_parametrized_tests`),
  `common_modules`, `common_optimizers`, `common_cuda` (memory-leak and
  non-default-stream guards), `common_mps`, and `common_distributed`.
