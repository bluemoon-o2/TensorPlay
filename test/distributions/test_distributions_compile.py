"""Tests for compiling tp.distributions under default validate_args=True."""

from __future__ import annotations

import pytest
import tensorplay as tp


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_distributions_compile_with_default_validate_args(device):
    """Categorical and Normal log_prob compile cleanly with default validate_args=True."""
    f_cat = tp.compile(
        lambda logits, acts: tp.distributions.Categorical(logits=logits)
        .log_prob(acts)
        .mean()
    )
    logits = tp.randn(8, 3, device=device, requires_grad=True)
    acts = tp.randint(0, 3, (8,), device=device)
    out_c = f_cat(logits, acts)
    out_c.backward()
    assert logits.grad is not None
    ref_c = tp.distributions.Categorical(logits=logits.detach()).log_prob(acts).mean()
    assert tp.allclose(out_c, ref_c, atol=1e-5)

    f_norm = tp.compile(
        lambda loc, scale, val: tp.distributions.Normal(loc, scale).log_prob(val).mean()
    )
    loc = tp.randn(8, 2, device=device, requires_grad=True)
    scale = tp.ones(8, 2, device=device, requires_grad=True)
    val = tp.randn(8, 2, device=device)
    out_n = f_norm(loc, scale, val)
    out_n.backward()
    assert loc.grad is not None and scale.grad is not None
    ref_n = tp.distributions.Normal(loc.detach(), scale.detach()).log_prob(val).mean()
    assert tp.allclose(out_n, ref_n, atol=1e-5)
