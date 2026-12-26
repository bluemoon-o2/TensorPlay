```{eval-rst}
.. currentmodule:: tensorplay.func
```

(ux-limitations)=

# UX limitations

The transforms work best on pure functions: functions whose output is
completely determined by their inputs and that do not perform side effects.
Certain in-place operations are also supported. Writing code compatible
with the transforms may involve changing habits, but in exchange the
transforms let you express quantities — per-sample gradients, ensembles,
higher-order derivatives — that are awkward to compute any other way.

## General limitations

All transforms share one rule: everything you want out of a function must
be *returned* from it. Assigning to a global variable (or to a mutable
object captured from outside) does compute — the assignments happen — but
the transform does not track them, so they cannot be differentiated or
mapped over.

So, instead of the following:

```python
import tensorplay as tp
from tensorplay.func import grad, vmap

intermediate = None

def f(x):
    global intermediate
    intermediate = x.sin()      # computed, but invisible to the transform
    return intermediate.sin()

x = tp.randn([])
grad_x = grad(f)(x)             # fine, but `intermediate` is not a result
```

return the intermediate and mark it as auxiliary data:

```python
def f(x):
    intermediate = x.sin()
    return intermediate.sin(), intermediate

grad_x, intermediate = grad(f, has_aux=True)(x)
```

## `tensorplay.autograd` APIs

Using `tensorplay.autograd.grad` or `Tensor.backward` *inside* a function
being transformed is not supported. Under {func}`vmap` the call raises
`IndexError` (the batched tensor does not survive the plain-autograd
boundary), and under {func}`grad` the graph is silently severed — the inner
call runs on detached tensors and the outer gradient comes out zero. Use
the transform equivalents instead:

- `tensorplay.autograd.grad`, `Tensor.backward` → {func}`vjp` or {func}`grad`
- forward-mode products → {func}`jvp`
- Jacobians → {func}`jacrev` or {func}`jacfwd`
- Hessians → {func}`hessian`

## vmap limitations

{func}`vmap` is the most restrictive transform. The gradient-related
transforms ({func}`grad`, {func}`vjp`, {func}`jvp`) do not have the
restrictions listed here; {func}`jacfwd` and {func}`hessian` build on
forward-mode machinery and are subject to their own coverage gaps.

`vmap(func)` returns a function that maps `func` over some new dimension of
each tensor input. The mental model is a for-loop: for pure functions,
`vmap(f)(x)` is equivalent to `tp.stack([f(x_i) for x_i in x.unbind(0)])`.

### Operator coverage

{func}`vmap` executes `func` over batched inputs using dedicated C++ batching
rules (**322** rules across unary/binary math, reductions, normalizations,
convolutions, pooling, indexing, linear algebra, sorting/topk, `einsum`,
`dropout`, `masked_fill`, batched in-place updates, attention, and random
factories) backed by a **generic boxed loop fallback** registered on all six
`Vmap` dispatch keys (`VmapCPU`, `VmapCUDA`, `VmapPrivateUse1`, `VmapMeta`,
`VmapMPS`, `VmapVulkan`).

- **Dedicated vectorized rules** cover arithmetic (`+`, `-`, `*`, `/`, `**`,
  unary `-`), elementwise math (`abs`, `exp`, `log`, `sqrt`, `sin`, `cos`,
  `tanh`, `sigmoid`, `relu`, ...), matrix ops (`matmul`, `mm`, `bmm`,
  `addmm`, `baddbmm`), reductions (`sum`, `mean`, `max`, `argmax`, `cumsum`,
  `logsumexp`), softmax (`softmax`, `log_softmax`), normalization layers
  (`layer_norm`, `batch_norm`, `group_norm`), shape/view/indexing ops
  (`reshape`, `view`, `transpose`, `permute`, `movedim`, `squeeze`,
  `unsqueeze`, `expand`, `contiguous`, `stack`, `cat`, `index_select`,
  `narrow`, `select`, `tril`, `triu`, `diagonal`, `where`, `masked_fill`,
  `topk`, `sort`, `einsum`, `dropout`), factories (`zeros`, `ones`, `randn`,
  `randn_like`, `new_*`), and batched in-place updates (`add_`, `mul_`, `fill_`,
  `zero_`).
- **Generic boxed fallback**: operators without a dedicated batching rule
  automatically fall back to per-slice boxed execution across the batch
  dimension when their inputs/outputs have uniform shapes across slices.
- **Custom `autograd.Function`**: subclasses opt in by setting
  `generate_vmap_rule = True` or implementing `@staticmethod def vmap(info, in_dims, *args)`.

Operators whose output shapes vary per sample (such as `nonzero`) or that
collapse a batched tensor into a single Python scalar (`.item()`) still raise
cleanly because no uniform stacked batch tensor exists.

### In-place operations

Prefer out-of-place operations under `vmap` whenever possible. Dedicated
batching rules support common in-place operations (`add_`, `mul_`, `fill_`,
`zero_`, `copy_`) when the mutated tensor is itself batched; in-place
mutations on an unbatched tensor with batched operands still raise cleanly
rather than silently corrupting batch slices.

### Data-dependent operations

`.item()` raises `RuntimeError` under `vmap` — converting a batched value
to a scalar is rejected because the result would depend on which sample is
looked at — and `nonzero` raises `NotImplementedError`; the output of a
data-dependent op varies per sample, so no single stacked result exists.
Rewrite the code to avoid materializing per-sample shapes.

### Data-dependent Python control flow

:::{warning}
The condition of an `if` (or a `while`/`for` test) must not be a tensor
being mapped over. The boolean conversion fails with a `RuntimeError` that
explains the problem:

```python
def relu(x):
    if x > 0:      # x is a mapped tensor here: do not do this
        return x
    return 0 * x

vmap(relu)(tp.randn(3))
# RuntimeError: item() is not supported on a vmap-batched tensor;
# data-dependent control flow cannot see per-batch values. ...
```

Re-express value-dependent branches with {func}`tensorplay.where`, whose
comparison and selection rules are supported.
:::

### The `out=` keyword

The public operator signatures do not accept `out=` (passing one raises
`TypeError` about the argument combination), so there is no `out=` form
for `vmap` to transform.

### Randomness

The intent of a random operation under `vmap` is ambiguous — should every
sample see fresh values, or the same ones? — so `vmap` takes a
`randomness` flag instead of guessing:

- `"error"` (the default): any random operation raises
  `RuntimeError: random operations are not allowed under randomness=error`.
- `"different"`: elements of the batch draw different values.
- `"same"`: every element of the batch sees the same value.

```python
def add_noise(x):
    return x + tp.randn(())

x = tp.ones(3)
r = vmap(add_noise, randomness="same")(x)
assert (r == r[0]).all()          # one value, repeated

r = vmap(add_noise, randomness="different")(x)
assert (r != r[0]).any()          # fresh value per sample
```

An invalid value raises before the call: only `"error"`, `"different"`,
and `"same"` are accepted. The flag governs random tensor factories such as
`tp.randn`, `tp.randn_like`, `tp.rand`, and in-place random distributions.

## Composability

Verified compositions of the transforms with each other:

| Composition | Status |
| --- | --- |
| `vmap(grad(f))`, differentiable argument shared via `in_dims=None` | works — per-sample gradients |
| `vmap(vmap(f))` | works — two independent batch dimensions |
| `grad(vmap(f))` | works |
| `vmap(functionalize(f))` & `functionalize(vmap(f))` | works — CPU and CUDA (`remove="mutations"` & `"mutations_and_views"`) |
| `vmap(vmap(functionalize(f)))` & `grad(vmap(vmap(functionalize(f))))` | works — nested batch-safe view/scatter functionalization |
| `hessian(f)` (forward-over-reverse on multi-argument functions) | works on CPU and CUDA |
| `jacrev(jacfwd(jacrev(f)))` (3rd-order mixed AD through view/reshape/permute) | works on CPU and CUDA |

## Norm layers

Dedicated `vmap` batching rules cover `layer_norm`, `batch_norm`, and
`group_norm` on CPU and CUDA. For `BatchNorm` modules that update running
statistics in place during training, see [patching batch norm](func.batch_norm.md)
before transforming stateful modules with functional transforms.
