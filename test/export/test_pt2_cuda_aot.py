"""End-to-end tests for CPU and CUDA .pt2 native AOT execution."""

from __future__ import annotations

import io
import os
import subprocess
import sys

import pytest

import tensorplay as tp
import tensorplay.compiler as tp_compiler
import tensorplay.export as tp_export
from tensorplay.compiler.backends.stax.gpu_package import build_gpu_package
from tensorplay.export.pt2_archive import (
    TPCompiledModel,
    is_pt2_package,
    load_pt2,
    load_weights_to_pt2_contents,
    package_pt2,
)

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


class _SmallMLP(tp.nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 16) -> None:
        super().__init__()
        self.fc1 = tp.nn.Linear(in_dim, hidden)
        self.ln = tp.nn.LayerNorm(hidden)
        self.fc2 = tp.nn.Linear(hidden, out_dim)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(tp.nn.functional.relu(self.ln(self.fc1(x))))


def test_cpu_pt2_aoti_roundtrip_and_weight_swap(tmp_path):
    model = _SmallMLP(16, 32, 8).eval()
    x = tp.randn(4, 16)
    ep = tp_export.export(model, x)

    pt2_path = str(tmp_path / "cpu_mlp.pt2")
    tp_compiler.aoti_compile_and_package(
        ep,
        package_path=pt2_path,
        model_name="mlp",
        extra_files={"info.txt": "cpu-aoti"},
        include_exported_program=True,
    )
    assert is_pt2_package(pt2_path)

    contents = load_pt2(pt2_path)
    assert "mlp" in contents.exported_programs
    assert "mlp" in contents.tp_runners
    assert contents.extra_files["info.txt"] == "cpu-aoti"

    runner = contents.tp_runners["mlp"]
    assert isinstance(runner, TPCompiledModel)
    meta = runner.get_metadata()
    assert meta["executable"] == "true"
    assert meta["device_type"] == "cpu"

    with tp.no_grad():
        ref = model(x)
        got = runner(x)
    assert tp.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Hot-swap weights via load_weights_to_pt2_contents
    new_state = {k: v * 0.5 for k, v in model.state_dict().items()}
    load_weights_to_pt2_contents(contents, {"mlp": new_state})
    model2 = _SmallMLP(16, 32, 8).eval()
    model2.load_state_dict(new_state)
    with tp.no_grad():
        assert tp.allclose(runner(x), model2(x), atol=1e-5, rtol=1e-5)
    runner.close()


def test_cpu_pt2_aoti_bytes_buffer_roundtrip():
    fn = lambda a: tp.relu(a * 2.0 + 1.0)
    x = tp.randn(8, 16)
    buf = io.BytesIO()
    tp_compiler.aoti_compile_and_package(fn, [x], package_path=buf)
    buf.seek(0)
    runner = tp_compiler.aoti_load_package(buf)
    assert tp.allclose(runner(x), fn(x), atol=1e-5)
    runner.close()


@requires_cuda
def test_cuda_pt2_aoti_mlp_cublas_and_triton(tmp_path):
    model = _SmallMLP(64, 128, 32).cuda().eval()
    x = tp.randn(8, 64, device="cuda")
    ep = tp_export.export(model, x)

    pt2_path = str(tmp_path / "cuda_mlp.pt2")
    tp_compiler.aoti_compile_and_package(
        ep,
        package_path=pt2_path,
        model_name="cuda_mlp",
        include_exported_program=True,
    )
    assert is_pt2_package(pt2_path)

    contents = load_pt2(pt2_path, device_index=0)
    runner = contents.tp_runners["cuda_mlp"]
    assert isinstance(runner, TPCompiledModel)
    meta = runner.get_metadata()
    assert meta["executable"] == "true"
    assert meta["device_type"] == "cuda"
    assert int(meta["num_triton_kernels"]) >= 1
    assert set(runner.get_constant_fqns()) >= {"fc1.weight", "fc2.bias", "ln.weight"}

    with tp.no_grad():
        ref = model(x)
        got = runner(x)
    assert got.device.type == "cuda"
    assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Also verify ExportedProgram restored from the same .pt2 stays on CUDA
    ep_loaded = contents.exported_programs["cuda_mlp"]
    with tp.no_grad():
        assert tp.allclose(ep_loaded(x), ref, atol=1e-4, rtol=1e-4)

    # Verify non-default CUDA stream execution
    stream = tp.cuda.Stream()
    x2 = tp.randn(8, 64, device="cuda")
    with tp.cuda.stream(stream), tp.no_grad():
        got_s = runner(x2)
        ref_s = model(x2)
    stream.synchronize()
    assert tp.allclose(got_s, ref_s, atol=1e-4, rtol=1e-4)

    # Verify hot-swapping CUDA weights (including H2D copy from CPU state_dict)
    cpu_new_state = {k: (v.detach().cpu() * -0.25) for k, v in model.state_dict().items()}
    runner.load_constants(
        cpu_new_state,
        check_full_update=True,
        user_managed=False,
        allow_h2d_copy=True,
    )
    model_swapped = _SmallMLP(64, 128, 32).cuda().eval()
    model_swapped.load_state_dict({k: v.cuda() for k, v in cpu_new_state.items()})
    with tp.no_grad():
        assert tp.allclose(runner(x2), model_swapped(x2), atol=1e-4, rtol=1e-4)
    runner.close()


@requires_cuda
def test_cuda_pt2_standalone_gpu_cubin_package(tmp_path):
    x = tp.randn(256, 512, device="cuda")
    gpu_dir = str(tmp_path / "gpu_pkg")
    build_gpu_package(
        lambda a: tp.nn.functional.layer_norm(tp.relu(a), (512,)),
        [x],
        gpu_dir,
    )
    pt2_path = str(tmp_path / "cubin_only.pt2")
    package_pt2(pt2_path, tp_files={"ln_relu": gpu_dir})

    runner = tp_compiler.aoti_load_package(pt2_path, model_name="ln_relu")
    got = runner(x)
    ref = tp.nn.functional.layer_norm(tp.relu(x), (512,))
    assert got.device.type == "cuda"
    assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)
    runner.close()


@requires_cuda
def test_cuda_pt2_executes_in_fresh_process(tmp_path):
    model = _SmallMLP(32, 64, 16).cuda().eval()
    x = tp.randn(4, 32, device="cuda")
    pt2_path = str(tmp_path / "deploy_cuda.pt2")
    tp_compiler.aoti_compile_and_package(model, [x], package_path=pt2_path)

    with tp.no_grad():
        ref = model(x).cpu().tolist()
    x_list = x.cpu().tolist()

    script = (
        "import json, tensorplay as tp; "
        f"runner = tp.compiler.aoti_load_package({pt2_path!r}); "
        f"x = tp.tensor({x_list!r}, dtype=tp.float32, device='cuda'); "
        "out = runner(x); "
        "tp.cuda.synchronize(); "
        "assert out.device.type == 'cuda'; "
        "print(json.dumps(out.cpu().tolist()))"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    import json

    got = tp.tensor(json.loads(res.stdout.strip()))
    assert tp.allclose(got, tp.tensor(ref), atol=1e-4, rtol=1e-4)
