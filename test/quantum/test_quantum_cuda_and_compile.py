"""Tests for tp.quantum CUDA multi-qubit Pauli Kronecker products and compiled circuits/VQE."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
from tensorplay import quantum as tq


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


@requires_cuda
def test_quantum_cuda_pauli_kron():
    terms = [(-1.0, "ZZ"), (-0.5, "XY"), (0.25, "IZ"), (0.75, "YX")]
    h = tq.Hamiltonian(terms, n_qubits=2)

    mat_cpu = h.matrix(device="cpu", c_dtype=tp.complex64)
    mat_cuda = h.matrix(device="cuda", c_dtype=tp.complex64)
    assert mat_cuda.device.type == "cuda"
    assert float((mat_cuda.cpu() - mat_cpu).abs().max().item()) <= 1e-6

    s0_cpu = tq.zeros_state(2, 1, device="cpu", dtype=tp.complex64)
    s0_cuda = tq.zeros_state(2, 1, device="cuda", dtype=tp.complex64)
    s1_cpu = tq.matrix_exp_evolve(s0_cpu, h, 0.25)
    s1_cuda = tq.matrix_exp_evolve(s0_cuda, h, 0.25)
    assert s1_cuda.device.type == "cuda"
    assert float((s1_cuda.cpu() - s1_cpu).abs().max().item()) <= 1e-5

    rho_cuda = tq.to_density(s1_cuda)
    e_rho = tq.energy_from_density(rho_cuda, h)
    e_sv = tq.energy(s1_cuda, h)
    assert e_rho.device.type == "cuda"
    assert float((e_rho - e_sv).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_quantum_compile_circuit_and_vqe(device):
    tp.manual_seed(11)
    a = tp.randn(2, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_(True)

    def f(x):
        c = tq.Circuit(2, batch=1, device=x.device, dtype=tp.complex64)
        c.ry(0, x[0])
        c.cx(0, 1)
        return tq.expectation(c(), "ZZ").sum()

    y = tp.compile(f)(a)
    y.backward()
    y_ref = f(a_ref)
    y_ref.backward()

    assert float((y - y_ref).abs().item()) <= 1e-6
    assert a.grad is not None
    assert float((a.grad - a_ref.grad).abs().max().item()) <= 1e-5

    ham = tq.Hamiltonian([(-1.0, "ZZ"), (-0.5, "XI"), (-0.5, "IX")], n_qubits=2)
    ang = nn.Parameter(tp.randn(2, 2, 2, device=device))
    ang_ref = nn.Parameter(ang.detach().clone())

    def energy_fn(theta):
        c = tq.Circuit(2, batch=1, device=theta.device, dtype=tp.complex64)
        for w in range(2):
            c.ry(w, theta[0, 0, w])
            c.rz(w, theta[0, 1, w])
        c.cx(0, 1)
        for w in range(2):
            c.ry(w, theta[1, 0, w])
            c.rz(w, theta[1, 1, w])
        return tq.energy(c(), ham).squeeze(0)

    cf = tp.compile(energy_fn)
    e = cf(ang)
    assert e.requires_grad
    e.backward()
    e_ref = energy_fn(ang_ref)
    e_ref.backward()

    assert float((e - e_ref).abs().item()) <= 1e-5
    assert ang.grad is not None
    assert float((ang.grad - ang_ref.grad).abs().max().item()) <= 1e-5
