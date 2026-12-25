"""End-to-end tests for Stax Gen-3 architecture:
- Symbolic chunk/split, silu(inplace=False), and inference_mode exact_narrowing fixes
- Multi-backend TargetSpec registry (17 accelerator/DSA families + edge targets)
- Fork-free KernelProvider capability negotiation (TLE/CuTeDSL/TileLang/Triton/EdgeCpp)
- White-box StageCheckpoints, NumericalContract, and 3-tier static analyzer
- Multi-bucket SharedScratchArena, exact lifetime & 2-component affine buffer planners
- ProgramGraph, Dinic weighted antichain residency verification, and hierarchical Mesh SBP
- Single-launch Persistent Cooperative Megakernel & Fused SwiGLU GEMM on CUDA
- Code-enforced Agent optimization loop (`tools.tp_opt`) and hard gates
- Multi-bucket `.play` self-verifying packaging + C++20 `edge_cpp` live execution
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.analyze import (
    analyze_compiled_triton_kernel,
    analyze_schedule,
    analyze_ttgir_text,
    diff_analyses,
    evaluate_cubin_programs,
)
from tensorplay.compiler.backends.stax.checkpoint import (
    CheckpointSession,
    CheckpointStopRequested,
    NumericalContract,
    StageCheckpoint,
)
from tensorplay.compiler.backends.stax.codegen.edge_cpp import (
    EdgeCppRunner,
    compile_edge_cpp_swiglu,
)
from tensorplay.compiler.backends.stax.kernel_providers import (
    negotiate_kernel_provider,
    probe_tle_capabilities,
    summarize_providers,
)
from tensorplay.compiler.backends.stax.memory_plan import (
    AffineBufferSpec,
    BufferLifetime,
    SharedScratchArena,
    plan_affine_pool,
    plan_buffers,
    plan_multi_bucket_pool,
    verify_allocation,
)
from tensorplay.compiler.backends.stax.programs import (
    ExecutionTier,
    MeshPlacement,
    ProgramNode,
    SBPBroadcast,
    SBPPartial,
    SBPSplit,
    assign_critical_path_streams,
    estimate_reshard_cycles,
    maximum_antichain_weight,
    plan_execution_program,
    select_optimal_matmul_sharding,
    verify_joint_resources,
)
from tensorplay.compiler.backends.stax.programs.mesh_sbp import DistributedTensorLayout
from tensorplay.compiler.backends.stax.runtime.device_interface import (
    GenericAcceleratorInterface,
    get_device_interface,
    register_device_interface,
)
from tensorplay.compiler.backends.stax.target_registry import (
    BackendCapabilitySpec,
    DeviceTopology,
    TargetSpec,
    detect_active_target,
    get_target_spec,
    list_target_specs,
    register_target_spec,
)
from tensorplay.export.play import save_multi_bucket_play, verify_play_archive
from tools.tp_opt import (
    MeasurementRecord,
    OptStateMachine,
    gain_exceeds_noise,
    run_generalization_gate,
    run_redline_gate,
)


# ---------------------------------------------------------------------------
# 1. Stax serving blockers: silu(inplace=False), dynamic chunk/split, inference cast
# ---------------------------------------------------------------------------

def test_silu_inplace_and_dynamic_chunk_split_cpu():
    def fn(x, w1, w2):
        h = F.linear(x, w1)
        g, u = h.chunk(2, dim=-1)
        return F.linear(F.silu(g, inplace=False) * u, w2)

    w1 = tp.randn(32, 16) * 0.1
    w2 = tp.randn(16, 16) * 0.1
    compiled = tp.compile(fn, backend="stax", dynamic=True, strict_native=True)
    for rows in (8, 4, 16, 5):
        x = tp.randn(rows, 16)
        ref = fn(x, w1, w2)
        out = compiled(x, w1, w2)
        assert tuple(out.shape) == tuple(ref.shape)
        assert tp.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_dynamic_split_and_inference_mode_cast():
    def fn(x, rms_w):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * rms_w
        parts = xn.split(8, dim=-1)
        return parts[0] + parts[1]

    rms_w = tp.ones(16, dtype=tp.float32)
    rms_w.requires_grad_(True)
    compiled = tp.compile(fn, backend="stax", dynamic=True, strict_native=True)
    with tp.inference_mode():
        for rows in (6, 3, 12):
            x = tp.randn(rows, 16, dtype=tp.float32)
            assert tp.allclose(compiled(x, rms_w), fn(x, rms_w), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. TargetSpec registry (17+ hardware families) & fork-free Kernel Providers
# ---------------------------------------------------------------------------

def test_target_registry_covers_heterogeneous_families():
    names = set(list_target_specs())
    expected_subset = {
        "nvidia-sm80",
        "nvidia-sm86",
        "nvidia-sm90",
        "nvidia-sm100",
        "nvidia-sm120",
        "nvidia-tileir",
        "amd-gfx942",
        "amd-gfx1100",
        "amd-gfx1201",
        "metax-c550",
        "iluvatar-bi-v150",
        "iluvatar-mr100",
        "ascend-910",
        "mthreads-mp31",
        "enflame-gcu400",
        "cambricon-mlu590",
        "hcu-gfx928",
        "kunlunxin-xpu3",
        "thead-ppu",
        "tsingmicro-tx81",
        "thrive-dsa",
        "sunrise-s2",
        "huixi-rpu-v1",
        "evas-epoch100",
        "cpu-x86_64",
        "cpu-aarch64",
        "spacemit-k3",
        "hexagon-v73",
        "hexagon-v81",
        "espressif-esp32p4",
    }
    assert expected_subset.issubset(names)

    h800 = get_target_spec("nvidia-sm90")
    occ = h800.topology.estimate_occupancy(
        registers_per_thread=64, num_warps=4, shared_memory_bytes=32768
    )
    assert occ["waves_per_sm"] >= 4
    assert h800.capabilities.supports("async_mma", "tma_descriptor", "pdl", "cooperative_grid")

    # Plugin registration test.
    custom = TargetSpec(
        topology=DeviceTopology(
            profile_id="custom-npu-test",
            target_name="custom-npu-v1",
            vendor="custom",
            backend_kind="custom_npu",
            arch="v1",
            warp_size=16,
            binary_ext="cbin",
            sm_count=16,
            l2_cache_bytes=16 * 1024 * 1024,
            shared_memory_per_sm_bytes=128 * 1024,
        ),
        capabilities=BackendCapabilitySpec(dsa_explicit_buffers=True),
    )
    register_target_spec(custom)
    assert get_target_spec("custom-npu-v1").topology.binary_ext == "cbin"


def test_kernel_provider_negotiation_and_tle_probe():
    active = detect_active_target()
    summary = summarize_providers(active)
    assert summary["target"]["name"] == active.name
    assert len(summary["providers"]) >= 5

    tle_info = probe_tle_capabilities("nvidia")
    assert "available" in tle_info

    edge_sel = negotiate_kernel_provider(
        ["static_cpp_microkernel"], target=get_target_spec("hexagon-v81")
    )
    assert edge_sel.matched
    assert edge_sel.provider.name == "edge_cpp"

    # Verify GenericAcceleratorInterface wraps arbitrary module objects cleanly.
    class _FakeMod:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_device():
            return 2

        @staticmethod
        def get_device_capability(dev=None):
            return (9, 0)

    iface = GenericAcceleratorInterface(_FakeMod(), device_type="fake_accel")
    assert iface.is_available() is True
    assert iface.current_device() == 2
    assert iface.get_compute_capability() == 90


# ---------------------------------------------------------------------------
# 3. White-box StageCheckpoints, NumericalContract & 3-tier stax analyze
# ---------------------------------------------------------------------------

def test_whitebox_checkpoints_stop_diff_verify(tmp_path: Path):
    def fn(x):
        return (x * 2.0 + 1.0).relu()

    contract = NumericalContract(profile="inference_bf16", rtol=2e-2, atol=1e-2)
    with CheckpointSession(
        region_name="relu_affine",
        target_name="cpu-x86_64",
        dump_dir=tmp_path,
        numerical_contract=contract,
    ) as sess:
        compiled = tp.compile(fn, backend="stax", strict_native=True)
        out = compiled(tp.randn(8, 16))
        assert out.shape == (8, 16)

    assert "captured" in sess.checkpoints
    assert "scheduled" in sess.checkpoints
    assert "codegen" in sess.checkpoints
    assert sess.checkpoints["scheduled"].parent_hash == sess.checkpoints["captured"].semantic_hash
    assert sess.checkpoints["codegen"].verify()["ok"]

    reloaded = StageCheckpoint.load(tmp_path / "captured.checkpoint.json")
    assert reloaded.verify()["ok"]
    diff = sess.checkpoints["captured"].diff(sess.checkpoints["scheduled"])
    assert diff["hash_changed"]

    # Verify intentional stop_after halts cleanly before codegen.
    with pytest.raises(CheckpointStopRequested) as exc_info:
        with CheckpointSession(region_name="stop_test", stop_after="captured"):
            c2 = tp.compile(lambda z: z + 3.0, backend="stax", strict_native=True)
            c2(tp.randn(4, 4))
    assert exc_info.value.checkpoint.stage == "captured"


def test_three_tier_static_analyzer_rules_and_diff():
    # Tier 1: schedule rules
    nodes = [
        {"name": "k0", "op": "triton_poi_add"},
        {"name": "k1", "op": "tensors.concat"},
        {"name": "k2", "op": "tensors.slice"},
        {"name": "k3", "op": "triton_red_rmsnorm"},
        {"name": "k4", "op": "triton_poi_mul"},
        {"name": "k5", "op": "triton_poi_silu"},
        {"name": "k6", "op": "triton_poi_cast"},
        {"name": "k7", "op": "triton_poi_sub"},
    ]
    doc_sched = analyze_schedule(
        region_name="frag_region",
        nodes=nodes,
        workspace_bytes=128 * 1024 * 1024,
    )
    rules_hit = {f.rule for f in doc_sched.findings}
    assert {
        "schedule/unfused-concat",
        "schedule/unfused-slice",
        "schedule/standalone-elementwise",
        "schedule/standalone-reduce",
        "schedule/workspace-bloat",
        "schedule/launch-fragmentation",
    }.issubset(rules_hit)

    # Tier 2: balanced-bracket TTGIR convert_layout + smem pressure
    sample_ttgir = '''
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:86", "ttg.shared" = 81920 : i32} {
  tt.func public @sample_k(%arg0: !tt.ptr<bf16>) {
    %0 = ttg.convert_layout %a {extra = {nested = 1}} : tensor<64x128xf32, #ttg.blocked<{sizePerThread = [1, 4]}>> -> tensor<64x128xf32, #ttg.nvidia_mma<{versionMajor = 2}>>
    gpu.barrier
    tt.return
  }
}
'''
    doc_ttgir = analyze_ttgir_text(sample_ttgir, target=get_target_spec("nvidia-sm86"))
    ttgir_rules = {f.rule for f in doc_ttgir.findings}
    assert "ttgir/convert-layout" in ttgir_rules
    assert "ttgir/high-smem-pressure" in ttgir_rules

    # Tier 3: CUBIN rules + diff
    bad_prog = {
        "symbol": "hot_k",
        "registers": 144,
        "stack_frame_bytes": 64,
        "shared_memory_bytes": 16384,
        "local_loads": 4,
        "local_stores": 2,
        "ld_global_128": 0,
        "ld_global_64": 6,
        "ld_global_32_or_less": 8,
        "tma_bulk_loads": 0,
        "pdl_wait_count": 1,
        "pdl_launch_dependents_count": 0,
        "bar_sync_count": 2,
        "instruction_count": 200,
    }
    good_prog = {
        **bad_prog,
        "registers": 48,
        "stack_frame_bytes": 0,
        "local_loads": 0,
        "local_stores": 0,
        "ld_global_128": 16,
        "pdl_launch_dependents_count": 1,
    }
    doc_before = evaluate_cubin_programs(
        [bad_prog], target=get_target_spec("nvidia-sm86"), num_warps=8
    )
    doc_after = evaluate_cubin_programs(
        [good_prog], target=get_target_spec("nvidia-sm86"), num_warps=8
    )
    assert {
        "cubin/register-spill",
        "cubin/low-occupancy",
        "cubin/narrow-global-loads",
        "cubin/asymmetric-pdl",
    } == {f.rule for f in doc_before.findings}
    assert len(doc_after.findings) == 0
    delta = diff_analyses(doc_before, doc_after)
    assert len(delta["removed"]) == 4
    assert len(delta["added"]) == 0
    assert delta["metric_deltas"]["hot_k"]["registers"]["delta"] == -96


# ---------------------------------------------------------------------------
# 4. Multi-bucket SharedScratchArena, exact lifetime & affine buffer planners
# ---------------------------------------------------------------------------

def test_memory_planner_exact_affine_and_multi_bucket():
    lifetimes = [
        BufferLifetime("a", 4096, 0, 2),
        BufferLifetime("b", 8192, 1, 3),
        BufferLifetime("c", 4096, 3, 5),
        BufferLifetime("d", 8192, 4, 6),
        BufferLifetime("e", 2048, 6, 7),
    ]
    plan = plan_buffers(lifetimes, granularity=256)
    verify_allocation(lifetimes, plan)
    # Peak simultaneous live is max(4+8, 8+4, 4+8, 8+2) = 12 KiB (vs 26 KiB unshared).
    assert plan.pool_bytes == 12288
    assert plan.reuse_ratio < 0.5

    # 2-component symbolic affine pool: verify ZERO overlap across S in (1, 16, 64, 512, 2048).
    specs = [
        AffineBufferSpec("fixed_meta", fixed_bytes=1024, linear_bytes=0, live_start=0, live_end=5),
        AffineBufferSpec("act0", fixed_bytes=0, linear_bytes=4096, live_start=0, live_end=2),
        AffineBufferSpec("act1", fixed_bytes=256, linear_bytes=8192, live_start=1, live_end=3),
        AffineBufferSpec("act2", fixed_bytes=0, linear_bytes=4096, live_start=3, live_end=5),
    ]
    affine = plan_affine_pool(specs, symbol="T", lower=1, upper=2048, granularity=256)
    for sym_s in (1, 16, 64, 512, 2048):
        concrete_lts = [
            BufferLifetime(
                s.buffer_id, s.fixed_bytes + s.linear_bytes * sym_s, s.live_start, s.live_end
            )
            for s in specs
        ]
        offsets = affine.materialize_at(sym_s)
        pool_sz = affine.pool_bytes_at(sym_s)
        for i in range(len(concrete_lts)):
            for j in range(i + 1, len(concrete_lts)):
                la, lb = concrete_lts[i], concrete_lts[j]
                if not (la.live_end < lb.live_start or lb.live_end < la.live_start):
                    sa, ea = offsets[la.buffer_id], offsets[la.buffer_id] + la.nbytes
                    sb, eb = offsets[lb.buffer_id], offsets[lb.buffer_id] + lb.nbytes
                    assert ea <= sb or eb <= sa, f"overlap at S={sym_s}"
        assert max(offsets[lt.buffer_id] + lt.nbytes for lt in concrete_lts) <= pool_sz

    # Multi-bucket shared pool: 4 buckets share ONE high-water slab!
    mb = plan_multi_bucket_pool(
        {
            "b512": [BufferLifetime("x", 512 * 4096, 0, 1), BufferLifetime("y", 512 * 4096, 2, 3)],
            "b1024": [BufferLifetime("x", 1024 * 4096, 0, 1), BufferLifetime("y", 1024 * 4096, 2, 3)],
            "b2048": [BufferLifetime("x", 2048 * 4096, 0, 1), BufferLifetime("y", 2048 * 4096, 2, 3)],
        }
    )
    assert mb.shared_pool_bytes == 2048 * 4096
    assert mb.savings_ratio > 0.70

    arena = SharedScratchArena(mb.shared_pool_bytes, device="cpu")
    v1 = arena.view(0, (16, 32), tp.float32)
    v2 = arena.view(4096, (16, 32), tp.float32)
    v1.fill_(3.5)
    v2.fill_(-1.25)
    assert float(v1.sum().item()) == pytest.approx(3.5 * 512)
    assert float(v2.sum().item()) == pytest.approx(-1.25 * 512)


# ---------------------------------------------------------------------------
# 5. ProgramGraph, Dinic weighted antichain residency & hierarchical Mesh SBP
# ---------------------------------------------------------------------------

def test_dinic_antichain_matches_bruteforce_and_program_elevation():
    # Diamond + side branch DAG
    progs = [
        ProgramNode("root", (), grid=(32, 1, 1), num_warps=4, registers_per_thread=48, shared_memory_bytes=16384),
        ProgramNode("left", ("root",), grid=(32, 1, 1), num_warps=4, registers_per_thread=48, shared_memory_bytes=32768),
        ProgramNode("right", ("root",), grid=(32, 1, 1), num_warps=4, registers_per_thread=48, shared_memory_bytes=32768),
        ProgramNode("side", (), grid=(32, 1, 1), num_warps=4, registers_per_thread=48, shared_memory_bytes=24576),
        ProgramNode("join", ("left", "right"), grid=(32, 1, 1), num_warps=4, registers_per_thread=48, shared_memory_bytes=8192),
    ]
    ancestors = [
        frozenset(),
        frozenset({0}),
        frozenset({0}),
        frozenset(),
        frozenset({0, 1, 2}),
    ]
    weights = [10, 40, 35, 25, 15]
    exact_dinic = maximum_antichain_weight(ancestors, weights)

    # Brute-force verify across all subsets.
    best_bf = 0
    for r in range(1, len(weights) + 1):
        for comb in itertools.combinations(range(len(weights)), r):
            ok = True
            for i in comb:
                for j in comb:
                    if i != j and i in ancestors[j]:
                        ok = False
                        break
            if ok:
                best_bf = max(best_bf, sum(weights[i] for i in comb))
    assert exact_dinic == best_bf == 100  # {left=40, right=35, side=25}

    streams = assign_critical_path_streams(progs)
    assert len(set(streams.values())) == 3

    topo_h800 = get_target_spec("nvidia-sm90").topology
    res = verify_joint_resources(progs, topo_h800, stream_assignment=streams)
    assert res["admitted"]

    # Elevate decode (batch=1) -> PERSISTENT_MEGAKERNEL; large prefill -> CONCURRENT_DAG
    decode_plan = plan_execution_program(
        "mlp_decode", progs, target=get_target_spec("nvidia-sm90"), batch_tokens=1, matmul_shape=(1, 2048, 6144)
    )
    assert decode_plan.tier == ExecutionTier.PERSISTENT_MEGAKERNEL
    assert decode_plan.cooperative_grid

    prefill_plan = plan_execution_program(
        "mlp_prefill", progs, target=get_target_spec("nvidia-sm90"), batch_tokens=1024, matmul_shape=(1024, 2048, 6144)
    )
    assert prefill_plan.tier == ExecutionTier.CONCURRENT_DAG

    # Hierarchical 4-chip x CTA Mesh SBP
    placement = MeshPlacement.from_topology(topo_h800, num_chips=4)
    assert placement.format_spec() == "cyx=4x8x16/cbb"
    p_layout = DistributedTensorLayout((1, 4096), 2, placement, (SBPPartial(), SBPBroadcast(), SBPSplit(1)))
    b_layout = DistributedTensorLayout((1, 4096), 2, placement, (SBPBroadcast(), SBPBroadcast(), SBPSplit(1)))
    assert estimate_reshard_cycles(p_layout, b_layout, topo_h800) > 8000.0
    sharding = select_optimal_matmul_sharding(1, 2048, 6144, 2, topo_h800, num_chips=4)
    assert sharding["placement"] == "cyx=4x8x16/cbb"


# ---------------------------------------------------------------------------
# 6. Agent optimization state machine (`tools.tp_opt`) + hard gates
# ---------------------------------------------------------------------------

def test_tp_opt_state_machine_replay_and_gates(tmp_path: Path):
    sm = OptStateMachine(tmp_path)
    sm.freeze_task(
        {"workload": "qwen3_decode_mlp", "metric": "latency"},
        policy={"noise_pct": 2.0, "device_model": "RTX 3090", "no_gain_rounds": 2},
    )
    base = MeasurementRecord(
        measurement_id="m0",
        kind="baseline",
        metric="latency",
        unit="us",
        direction="lower",
        runs=(100.0, 102.0, 101.0),
        statistic="median",
        value=101.0,
        hardware="NVIDIA GeForce RTX 3090",
        numerics="pass",
    )
    sm.record_measurement(base)
    sm.start_s1()
    sm.start_loop()
    for _ in range(5):
        sm.advance_stage()
    cand = MeasurementRecord(
        measurement_id="m1",
        kind="candidate",
        metric="latency",
        unit="us",
        direction="lower",
        runs=(80.0, 81.0, 79.0),
        statistic="median",
        value=80.0,
        hardware="NVIDIA GeForce RTX 3090",
        numerics="pass",
        loop_id="g001",
    )
    sm.record_measurement(cand)
    assert sm.state["measurements"]["best"]["value"] == 80.0
    assert gain_exceeds_noise(80.0, 101.0, direction="lower", noise_pct=2.0)
    assert not gain_exceeds_noise(100.0, 101.0, direction="lower", noise_pct=2.0)
    sm.close_loop()
    assert sm.state["phase"] == "S2"

    # Simulate crash by deleting snapshot and replaying strictly from events.jsonl.
    sm.run_path.unlink()
    replayed = OptStateMachine(tmp_path)
    assert replayed.state["revision"] == sm.state["revision"]
    assert replayed.state["measurements"]["best"]["value"] == 80.0

    # Generalization gate across 8 heterogeneous targets.
    gen_res = run_generalization_gate()
    assert gen_res["passed"], gen_res

    # Redline gate on a clean temporary file.
    clean_file = tmp_path / "clean.py"
    clean_file.write_text("# TensorPlay neutral implementation\nx = 1\n", encoding="utf-8")
    assert run_redline_gate([clean_file])["passed"]


# ---------------------------------------------------------------------------
# 7. Edge C++20 live compile + run + .play v2 multi-bucket self-verification
# ---------------------------------------------------------------------------

def test_edge_cpp_live_execution_and_play_v2_self_verify(tmp_path: Path):
    H, I = 64, 128
    artifact = compile_edge_cpp_swiglu(H, I, output_dir=tmp_path / "edge")
    assert artifact.library_path.is_file()
    runner = EdgeCppRunner(artifact)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((H,), dtype=np.float32)
    rms_w = rng.standard_normal((H,), dtype=np.float32) * 0.1 + 1.0
    w_gu = rng.standard_normal((2 * I, H), dtype=np.float32) * 0.05
    w_dn = rng.standard_normal((H, I), dtype=np.float32) * 0.05

    y_edge = runner(x, rms_w, w_gu, w_dn)
    # Reference computation via TensorPlay CPU ops.
    xt = tp.from_numpy(x).unsqueeze(0)
    rmst = tp.from_numpy(rms_w)
    gut = tp.from_numpy(w_gu)
    dnt = tp.from_numpy(w_dn)
    xn = xt * tp.rsqrt((xt * xt).mean(dim=-1, keepdim=True) + 1e-6) * rmst
    h = F.linear(xn, gut)
    g, u = h[:, :I], h[:, I:]
    y_ref = (xt + F.linear(F.silu(g) * u, dnt)).squeeze(0).numpy()
    np.testing.assert_allclose(y_edge, y_ref, atol=1e-4, rtol=1e-4)

    # Package shared weights + multi-bucket plan + compiled edge_cpp binary into .play!
    play_path = tmp_path / "model_v2.play"
    meta = save_multi_bucket_play(
        play_path,
        model_name="tiny_swiglu",
        weights={
            "rms_w": rms_w.tobytes(),
            "w_gu": w_gu.tobytes(),
            "w_dn": w_dn.tobytes(),
        },
        buckets={
            "decode_1": {"tokens": 1, "mode": "persistent_megakernel"},
            "prefill_1024": {"tokens": 1024, "mode": "shared_pool_static"},
        },
        shared_pool_bytes=artifact.scratch_bytes,
        numerical_contract=NumericalContract(profile="edge_fp32", rtol=1e-4, atol=1e-4).to_dict(),
        target_artifacts={
            f"cpu:{artifact.isa_tag}": {
                "symbol": artifact.symbol,
                "binary_bytes": artifact.library_path.read_bytes(),
                "scratch_bytes": artifact.scratch_bytes,
            }
        },
    )
    ver = verify_play_archive(play_path)
    assert ver["ok"], ver
    assert ver["abi_contract_verified"] is True
    assert ver["blob_count"] == 4  # 3 weights + 1 native edge .so

    # Tamper detection: corrupt 1 byte inside payload and confirm verify catches it.
    tampered = tmp_path / "tampered.play"
    raw = bytearray(play_path.read_bytes())
    raw[4096] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    bad_ver = verify_play_archive(tampered)
    assert not bad_ver["ok"]


# ---------------------------------------------------------------------------
# 8. CUDA live verification: Persistent Cooperative Megakernel + stax analyze
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_persistent_megakernel_multilayer_and_cubin_analysis():
    from tensorplay.compiler.backends.stax.programs import (
        PersistentDecodeMLP,
        PersistentMultiLayerMLP,
        fused_swiglu_gemm,
    )

    def ref_block(x, rms_w, w_gu, w_dn, eps=1e-6):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)).to(tp.bfloat16) * rms_w
        h = F.linear(xn, w_gu)
        inter = w_gu.shape[0] // 2
        g, u = h[:, :inter], h[:, inter:]
        return x + F.linear(F.silu(g) * u, w_dn)

    H, I = 1024, 3072
    x = tp.randn(1, H, dtype=tp.bfloat16, device="cuda")
    rms_w = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    w_gu = tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn = tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02

    mega = PersistentDecodeMLP(H, I, block_n_gu=4, block_n_dn=2, block_k=256, waves_per_sm=4)
    with tp.inference_mode():
        y_ref = ref_block(x, rms_w, w_gu, w_dn)
        for _ in range(3):
            y_mega = mega(x, w_gu, w_dn, rms_w)
        tp.cuda.synchronize()
    rel = (y_mega.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1.0)
    assert rel < 2e-2

    # Run live 3-tier static analyzer on the compiled megakernel's TTGIR & CUBIN!
    docs = analyze_compiled_triton_kernel(mega.last_compiled_kernel)
    assert "ttgir" in docs and "cubin" in docs
    cf = docs["cubin"].to_dict()["facts"]["programs"][0]
    assert cf["registers"] is not None and cf["registers"] > 0
    assert cf["stack_frame_bytes"] == 0
    assert cf["ld_global_128"] > 0

    # Multi-layer 4-block single-launch megakernel.
    L = 4
    rms_s = tp.randn(L, H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    gu_s = tp.randn(L, 2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    dn_s = tp.randn(L, H, I, dtype=tp.bfloat16, device="cuda") * 0.02
    ml = PersistentMultiLayerMLP(L, H, I, block_n_gu=4, block_n_dn=2, block_k=256, waves_per_sm=4)
    with tp.inference_mode():
        cur = x
        for l in range(L):
            cur = ref_block(cur, rms_s[l], gu_s[l], dn_s[l])
        y_ml = ml(x, rms_s, gu_s, dn_s)
        tp.cuda.synchronize()
    rel_ml = (y_ml.float() - cur.float()).abs().max().item() / max(cur.float().abs().max().item(), 1.0)
    assert rel_ml < 2.5e-2

    # Register-fused SwiGLU prefill GEMM.
    xm = tp.randn(128, H, dtype=tp.bfloat16, device="cuda")
    with tp.inference_mode():
        hm = F.linear(xm, w_gu)
        ref_sw = F.silu(hm[:, :I]) * hm[:, I:]
        out_sw = fused_swiglu_gemm(xm, w_gu)
        tp.cuda.synchronize()
    rel_sw = (out_sw.float() - ref_sw.float()).abs().max().item() / max(ref_sw.float().abs().max().item(), 1.0)
    assert rel_sw < 2e-2


# ---------------------------------------------------------------------------
# 9. Wave-2 CUDA tests: 14-op Full Transformer Layer, W4A16/FP8/Batched, Auto Elevation
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_full_transformer_decoder_layer_megakernel():
    import math
    from tensorplay.compiler.backends.stax.programs import (
        PersistentDecodeTransformerLayer,
        TransformerLayerConfig,
    )

    cfg = TransformerLayerConfig(
        hidden_size=1024,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=64,
        intermediate_size=3072,
    )
    H, Hq, Hkv, D, I = (
        cfg.hidden_size,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate_size,
    )
    max_seq = 512
    x = tp.randn(1, H, dtype=tp.bfloat16, device="cuda")
    n1 = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    n2 = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    w_qkv = tp.randn((Hq + 2 * Hkv) * D, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_o = tp.randn(H, Hq * D, dtype=tp.bfloat16, device="cuda") * 0.02
    w_gu = tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn = tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02
    theta = tp.randn(D // 2, dtype=tp.float32, device="cuda")
    cos, sin = tp.cos(theta), tp.sin(theta)
    kc_ref = tp.randn(max_seq, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1
    vc_ref = tp.randn(max_seq, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1
    kc_mega = kc_ref.clone()
    vc_mega = vc_ref.clone()

    for pos, splits in ((31, 1), (255, 8)):
        runner = PersistentDecodeTransformerLayer(
            cfg, kv_splits=splits, block_n_o=2, block_n_gu=4, block_n_dn=2, waves_per_sm=4
        )
        with tp.inference_mode():
            xf = x.float()
            xn1 = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n1
            qkv = F.linear(xn1, w_qkv).view(-1)
            q = qkv[: Hq * D].view(Hq, D).float()
            k = qkv[Hq * D : (Hq + Hkv) * D].view(Hkv, D).float()
            v = qkv[(Hq + Hkv) * D :].view(Hkv, D)
            half = D // 2
            q_rot = tp.cat([q[:, :half] * cos - q[:, half:] * sin, q[:, half:] * cos + q[:, :half] * sin], dim=-1).to(tp.bfloat16)
            k_rot = tp.cat([k[:, :half] * cos - k[:, half:] * sin, k[:, half:] * cos + k[:, :half] * sin], dim=-1).to(tp.bfloat16)
            kc_ref[pos] = k_rot
            vc_ref[pos] = v
            seq = pos + 1
            g = Hq // Hkv
            k_seq = kc_ref[:seq].permute(1, 0, 2).repeat_interleave(g, dim=0).float()
            v_seq = vc_ref[:seq].permute(1, 0, 2).repeat_interleave(g, dim=0).float()
            probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / (D ** 0.5), dim=-1)
            attn = tp.bmm(probs, v_seq).squeeze(1).reshape(1, Hq * D).to(tp.bfloat16)
            x_mid = x + F.linear(attn, w_o)
            xmf = x_mid.float()
            xn2 = (xmf * tp.rsqrt((xmf * xmf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n2
            h = F.linear(xn2, w_gu)
            y_ref = x_mid + F.linear(F.silu(h[:, :I]) * h[:, I:], w_dn)

            y_mega = runner(x, n1, w_qkv, cos, sin, kc_mega, vc_mega, w_o, n2, w_gu, w_dn, pos)
            tp.cuda.synchronize()
        rel = (y_mega.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1.0)
        assert rel < 2e-2
        assert (kc_mega[pos].float() - kc_ref[pos].float()).abs().max().item() < 3e-2
        assert (vc_mega[pos].float() - vc_ref[pos].float()).abs().max().item() < 3e-2

        docs = analyze_compiled_triton_kernel(runner.last_compiled_kernel)
        assert "cubin" in docs and docs["cubin"].to_dict()["facts"]["programs"][0]["ld_global_128"] > 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_quantized_w4a16_fp8_and_batched_megakernels():
    from tensorplay.compiler.backends.stax.programs import (
        PersistentBatchedDecodeMLP,
        PersistentDecodeMLP_FP8,
        PersistentDecodeMLP_W4A16,
        dequantize_w4a16,
        quantize_fp8_rowwise,
        quantize_pack_w4a16,
    )

    def ref_block(x, rw, gu, dn):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * rw
        h = F.linear(xn, gu)
        inter = gu.shape[0] // 2
        return x + F.linear(F.silu(h[:, :inter]) * h[:, inter:], dn)

    H, I = 1024, 3072
    x1 = tp.randn(1, H, dtype=tp.bfloat16, device="cuda")
    rw = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    w_gu = tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn = tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02

    # W4A16
    gu_q, gu_s = quantize_pack_w4a16(w_gu, group_size=128)
    dn_q, dn_s = quantize_pack_w4a16(w_dn, group_size=128)
    m_w4 = PersistentDecodeMLP_W4A16(H, I, group_size=128, block_n_gu=4, block_n_dn=2, waves_per_sm=4)
    with tp.inference_mode():
        y_ref_w4 = ref_block(x1, rw, dequantize_w4a16(gu_q, gu_s), dequantize_w4a16(dn_q, dn_s))
        y_w4 = m_w4(x1, gu_q, gu_s, dn_q, dn_s, rw)
        tp.cuda.synchronize()
    assert (y_w4.float() - y_ref_w4.float()).abs().max().item() / max(y_ref_w4.float().abs().max().item(), 1.0) < 2e-2

    # Universal FP8 E4M3FN
    gu_f8, gu_f8s = quantize_fp8_rowwise(w_gu)
    dn_f8, dn_f8s = quantize_fp8_rowwise(w_dn)
    m_f8 = PersistentDecodeMLP_FP8(H, I, block_n_gu=4, block_n_dn=2, waves_per_sm=4)
    with tp.inference_mode():
        y_ref_f8 = ref_block(
            x1,
            rw,
            (gu_f8.float() * gu_f8s.unsqueeze(-1)).to(tp.bfloat16),
            (dn_f8.float() * dn_f8s.unsqueeze(-1)).to(tp.bfloat16),
        )
        y_f8 = m_f8(x1, gu_f8, gu_f8s, dn_f8, dn_f8s, rw)
        tp.cuda.synchronize()
    assert (y_f8.float() - y_ref_f8.float()).abs().max().item() / max(y_ref_f8.float().abs().max().item(), 1.0) < 2e-2

    # Batched B=1..16 Tensor Core Persistent Megakernel
    m_bat = PersistentBatchedDecodeMLP(H, I, max_batch=16, waves_per_sm=2)
    for b in (1, 4, 8, 16):
        xb = tp.randn(b, H, dtype=tp.bfloat16, device="cuda")
        with tp.inference_mode():
            yr = ref_block(xb, rw, w_gu, w_dn)
            ym = m_bat(xb, w_gu, w_dn, rw)
            tp.cuda.synchronize()
        assert (ym.float() - yr.float()).abs().max().item() / max(yr.float().abs().max().item(), 1.0) < 2e-2


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_auto_pattern_elevation_via_tp_compile():
    H, I = 1024, 3072
    rw = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    w_gu = tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn = tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02
    rw.requires_grad_(True)
    w_gu.requires_grad_(True)
    w_dn.requires_grad_(True)

    # Case A: DenseMLP without RMSNorm/Residual (slice + sigmoid*gate*up form)
    def dense_mlp(x, gu, dn):
        h = F.linear(x, gu)
        g, u = h[:, :I], h[:, I:]
        return F.linear((g * g.sigmoid()) * u, dn)

    with CheckpointSession(region_name="auto_dense_mlp") as sess_a:
        c_dense = tp.compile(
            dense_mlp,
            backend="stax",
            dynamic=True,
            options={"stax.megakernel": True},
            strict_native=True,
        )
        with tp.inference_mode():
            for b in (1, 4, 64):
                x = tp.randn(b, H, dtype=tp.bfloat16, device="cuda")
                ref = dense_mlp(x, w_gu, w_dn)
                out = c_dense(x, w_gu, w_dn)
                tp.cuda.synchronize()
                assert tuple(out.shape) == (b, H)
                rel = (out.float() - ref.float()).abs().max().item() / max(ref.float().abs().max().item(), 1.0)
                assert rel < 2e-2
    assert any(
        s.selection_point == "megakernel_elevation"
        for s in sess_a.checkpoints["scheduled"].selections
    )

    # Case B: Full RMSNorm + chunk + F.silu + Residual elevated + CUDA Graph capture!
    def full_block(x, r, gu, dn):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * r
        h = F.linear(xn, gu)
        g, u = h.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, dn)

    c_full = tp.compile(
        full_block,
        backend="stax",
        options={"stax.megakernel": True, "stax.cudagraphs": True},
        strict_native=True,
    )
    x1 = tp.randn(1, H, dtype=tp.bfloat16, device="cuda")
    with tp.inference_mode():
        ref1 = full_block(x1, rw, w_gu, w_dn)
        out1 = c_full(x1, rw, w_gu, w_dn)
        out2 = c_full(x1, rw, w_gu, w_dn)
        tp.cuda.synchronize()
    assert (out1.float() - ref1.float()).abs().max().item() / max(ref1.float().abs().max().item(), 1.0) < 2e-2
    assert tp.allclose(out1, out2)


def test_edge_cpp_q4_0_openmp_and_fat_play_archive(tmp_path: Path):
    from tensorplay.compiler.backends.stax.codegen.edge_cpp import (
        EdgeCppQ4Runner,
        compile_edge_cpp_swiglu_q4_0,
        dequantize_q4_0_numpy,
        quantize_pack_q4_0_numpy,
    )

    H, I = 128, 256
    art_q4 = compile_edge_cpp_swiglu_q4_0(H, I, output_dir=tmp_path / "q4", openmp=True)
    art_f32 = compile_edge_cpp_swiglu(H, I, output_dir=tmp_path / "f32", openmp=True)
    run_q4 = EdgeCppQ4Runner(art_q4)
    run_f32 = EdgeCppRunner(art_f32)

    rng = np.random.default_rng(123)
    x = rng.standard_normal((H,), dtype=np.float32)
    rw = rng.standard_normal((H,), dtype=np.float32) * 0.1 + 1.0
    w_gu = rng.standard_normal((2 * I, H), dtype=np.float32) * 0.05
    w_dn = rng.standard_normal((H, I), dtype=np.float32) * 0.05
    gu_q, gu_s = quantize_pack_q4_0_numpy(w_gu)
    dn_q, dn_s = quantize_pack_q4_0_numpy(w_dn)

    y_q4 = run_q4(x, rw, gu_q, gu_s, dn_q, dn_s)
    y_ref = run_f32(x, rw, dequantize_q4_0_numpy(gu_q, gu_s), dequantize_q4_0_numpy(dn_q, dn_s))
    np.testing.assert_allclose(y_q4, y_ref, atol=1e-4, rtol=1e-4)

    fat_path = tmp_path / "cloud_and_edge_fat.play"
    save_multi_bucket_play(
        fat_path,
        model_name="qwen_mlp_q4_fat",
        weights={
            "rms_w": rw.tobytes(),
            "w_gu_q4": gu_q.tobytes(),
            "w_gu_s": gu_s.tobytes(),
            "w_dn_q4": dn_q.tobytes(),
            "w_dn_s": dn_s.tobytes(),
        },
        buckets={
            "decode_1": {"tokens": 1, "tier": "persistent_megakernel"},
            "decode_16": {"tokens": 16, "tier": "persistent_batched_tc"},
            "prefill_1024": {"tokens": 1024, "tier": "fused_swiglu_prefill"},
        },
        shared_pool_bytes=art_q4.scratch_bytes,
        target_artifacts={
            f"cpu:{art_q4.isa_tag}:q4_0": {
                "symbol": art_q4.symbol,
                "binary_bytes": art_q4.library_path.read_bytes(),
                "quantization": "q4_0",
            },
            "cuda:sm_86:w4a16": {
                "symbol": "_persistent_decode_mlp_w4a16_kernel",
                "quantization": "w4a16",
            },
        },
    )
    ver = verify_play_archive(fat_path)
    assert ver["ok"] and ver["abi_contract_verified"] is True


# ---------------------------------------------------------------------------
# 10. Wave-3 CUDA tests: Paged-KV W4A16, Multi-Layer Transformer, Sparse MoE
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_paged_kv_w4a16_transformer_megakernel():
    import math
    from tensorplay.compiler.backends.stax.programs import (
        PersistentDecodeTransformerLayer_PagedW4A16,
        TransformerLayerConfig,
        dequantize_w4a16,
        quantize_pack_w4a16,
    )

    cfg = TransformerLayerConfig(
        hidden_size=1024,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=64,
        intermediate_size=3072,
    )
    H, Hq, Hkv, D, I = (
        cfg.hidden_size,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.intermediate_size,
    )
    page_size = 16
    max_seq = 512
    num_pages = max_seq // page_size + 8

    tp.manual_seed(101)
    x = tp.randn(1, H, dtype=tp.bfloat16, device="cuda") * 0.5
    n1 = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    n2 = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    wqkv_q, wqkv_s = quantize_pack_w4a16(tp.randn((Hq + 2 * Hkv) * D, H, dtype=tp.bfloat16, device="cuda") * 0.02)
    wo_q, wo_s = quantize_pack_w4a16(tp.randn(H, Hq * D, dtype=tp.bfloat16, device="cuda") * 0.02)
    wgu_q, wgu_s = quantize_pack_w4a16(tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02)
    wdn_q, wdn_s = quantize_pack_w4a16(tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02)
    wqkv_dq, wo_dq = dequantize_w4a16(wqkv_q, wqkv_s), dequantize_w4a16(wo_q, wo_s)
    wgu_dq, wdn_dq = dequantize_w4a16(wgu_q, wgu_s), dequantize_w4a16(wdn_q, wdn_s)

    theta = tp.randn(D // 2, dtype=tp.float32, device="cuda")
    cos, sin = tp.cos(theta), tp.sin(theta)
    block_table = tp.randperm(num_pages, dtype=tp.int32, device="cuda")
    k_flat = tp.randn(max_seq, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1
    v_flat = tp.randn(max_seq, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1
    k_paged = tp.zeros(num_pages, page_size, Hkv, D, dtype=tp.bfloat16, device="cuda")
    v_paged = tp.zeros(num_pages, page_size, Hkv, D, dtype=tp.bfloat16, device="cuda")
    for lp in range(max_seq // page_size):
        pp = int(block_table[lp].item())
        k_paged[pp] = k_flat[lp * page_size : (lp + 1) * page_size]
        v_paged[pp] = v_flat[lp * page_size : (lp + 1) * page_size]

    runner = PersistentDecodeTransformerLayer_PagedW4A16(cfg, page_size=page_size, kv_splits=8)
    pos = 255
    with tp.inference_mode():
        xf = x.float()
        xn1 = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n1
        qkv = F.linear(xn1, wqkv_dq).view(-1)
        q = qkv[: Hq * D].view(Hq, D).float()
        k = qkv[Hq * D : (Hq + Hkv) * D].view(Hkv, D).float()
        v = qkv[(Hq + Hkv) * D :].view(Hkv, D)
        half = D // 2
        q_rot = tp.cat([q[:, :half] * cos - q[:, half:] * sin, q[:, half:] * cos + q[:, :half] * sin], dim=-1).to(tp.bfloat16)
        k_rot = tp.cat([k[:, :half] * cos - k[:, half:] * sin, k[:, half:] * cos + k[:, :half] * sin], dim=-1).to(tp.bfloat16)
        k_flat[pos] = k_rot
        v_flat[pos] = v
        g = Hq // Hkv
        k_seq = k_flat[: pos + 1].permute(1, 0, 2).repeat_interleave(g, dim=0).float()
        v_seq = v_flat[: pos + 1].permute(1, 0, 2).repeat_interleave(g, dim=0).float()
        probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / (D ** 0.5), dim=-1)
        attn = tp.bmm(probs, v_seq).squeeze(1).reshape(1, Hq * D).to(tp.bfloat16)
        x_mid = x + F.linear(attn, wo_dq)
        xmf = x_mid.float()
        xn2 = (xmf * tp.rsqrt((xmf * xmf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n2
        h = F.linear(xn2, wgu_dq)
        y_ref = x_mid + F.linear(F.silu(h[:, :I]) * h[:, I:], wdn_dq)

        y_w4 = runner(
            x, n1, wqkv_q, wqkv_s, cos, sin, k_paged, v_paged, block_table,
            wo_q, wo_s, n2, wgu_q, wgu_s, wdn_q, wdn_s, pos,
        )
        tp.cuda.synchronize()
    rel = (y_w4.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1.0)
    assert rel < 2.5e-2
    pp_cur = int(block_table[pos // page_size].item())
    assert (k_paged[pp_cur, pos % page_size].float() - k_flat[pos].float()).abs().max().item() < 3e-2
    assert (v_paged[pp_cur, pos % page_size].float() - v_flat[pos].float()).abs().max().item() < 3e-2
    assert getattr(runner.last_compiled_kernel, "n_spills", 0) == 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_multilayer_full_transformer_single_launch():
    from tensorplay.compiler.backends.stax.programs import (
        PersistentDecodeTransformerLayer,
        PersistentMultiLayerTransformer,
        TransformerLayerConfig,
    )

    L = 4
    cfg = TransformerLayerConfig(
        hidden_size=1024, num_q_heads=16, num_kv_heads=8, head_dim=64, intermediate_size=3072
    )
    H, Hq, Hkv, D, I = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.intermediate_size
    tp.manual_seed(202)
    x = tp.randn(1, H, dtype=tp.bfloat16, device="cuda") * 0.5
    n1 = tp.ones(L, H, dtype=tp.bfloat16, device="cuda")
    n2 = tp.ones(L, H, dtype=tp.bfloat16, device="cuda")
    wqkv = tp.randn(L, (Hq + 2 * Hkv) * D, H, dtype=tp.bfloat16, device="cuda") * 0.02
    wo = tp.randn(L, H, Hq * D, dtype=tp.bfloat16, device="cuda") * 0.02
    wgu = tp.randn(L, 2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02
    wdn = tp.randn(L, H, I, dtype=tp.bfloat16, device="cuda") * 0.02
    theta = tp.randn(D // 2, dtype=tp.float32, device="cuda")
    cos, sin = tp.cos(theta), tp.sin(theta)
    kc_init = tp.randn(L, 256, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1
    vc_init = tp.randn(L, 256, Hkv, D, dtype=tp.bfloat16, device="cuda") * 0.1

    single = PersistentDecodeTransformerLayer(cfg)
    multi = PersistentMultiLayerTransformer(L, cfg)
    pos = 127
    kc_r, vc_r = kc_init.clone(), vc_init.clone()
    kc_m, vc_m = kc_init.clone(), vc_init.clone()
    with tp.inference_mode():
        h_ref = x
        for l in range(L):
            h_ref = single(h_ref, n1[l], wqkv[l], cos, sin, kc_r[l], vc_r[l], wo[l], n2[l], wgu[l], wdn[l], pos)
        h_multi = multi(x, n1, wqkv, cos, sin, kc_m, vc_m, wo, n2, wgu, wdn, pos)
        tp.cuda.synchronize()
    rel = (h_multi.float() - h_ref.float()).abs().max().item() / max(h_ref.float().abs().max().item(), 1.0)
    assert rel < 2.5e-2
    assert (kc_m[:, pos].float() - kc_r[:, pos].float()).abs().max().item() < 3e-2
    assert (vc_m[:, pos].float() - vc_r[:, pos].float()).abs().max().item() < 3e-2
    if detect_active_target().topology.vendor == "nvidia":
        assert getattr(multi.last_compiled_kernel, "n_spills", 0) == 0
    else:
        assert getattr(multi.last_compiled_kernel, "n_spills", 0) <= 512


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_sparse_moe_bf16_and_w4a16_megakernels():
    from tensorplay.compiler.backends.stax.programs import (
        MoELayerConfig,
        PersistentDecodeMoELayer,
        PersistentDecodeMoELayer_W4A16,
        dequantize_w4a16,
        quantize_pack_w4a16,
        quantize_pack_w4a16_3d,
    )

    cfg = MoELayerConfig(
        hidden_size=1024,
        moe_intermediate_size=512,
        num_experts=16,
        top_k=4,
        shared_intermediate_size=256,
    )
    H, Im, E, K, Is = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, cfg.top_k, cfg.shared_intermediate_size
    tp.manual_seed(303)
    x = tp.randn(1, H, dtype=tp.bfloat16, device="cuda") * 0.5
    rms_w = tp.randn(H, dtype=tp.bfloat16, device="cuda") * 0.1 + 1.0
    w_router = tp.randn(E, H, dtype=tp.bfloat16, device="cuda") * 0.1
    w_gu = tp.randn(E, 2 * Im, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn = tp.randn(E, H, Im, dtype=tp.bfloat16, device="cuda") * 0.02
    w_gu_sh = tp.randn(2 * Is, H, dtype=tp.bfloat16, device="cuda") * 0.02
    w_dn_sh = tp.randn(H, Is, dtype=tp.bfloat16, device="cuda") * 0.02

    def ref_moe(gu_e, dn_e, gu_s, dn_s):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * rms_w
        logits = F.linear(xn, w_router).float().view(-1)
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = tp.topk(probs, K, dim=-1)
        top_w = top_w / top_w.sum()
        acc = tp.zeros(1, H, dtype=tp.float32, device="cuda")
        for s in range(K):
            eid = int(top_i[s].item())
            h_gu = F.linear(xn, gu_e[eid])
            acc = acc + top_w[s] * F.linear(F.silu(h_gu[:, :Im]) * h_gu[:, Im:], dn_e[eid]).float()
        hs = F.linear(xn, gu_s)
        acc = acc + F.linear(F.silu(hs[:, :Is]) * hs[:, Is:], dn_s).float()
        return (acc + x.float()).to(tp.bfloat16), top_i, top_w

    # BF16 Sparse MoE + Shared Expert
    moe_bf = PersistentDecodeMoELayer(cfg)
    with tp.inference_mode():
        y_ref_bf, ref_ids, ref_w = ref_moe(w_gu, w_dn, w_gu_sh, w_dn_sh)
        y_bf = moe_bf(x, w_router, w_gu, w_dn, rms_w=rms_w, w_gu_shared=w_gu_sh, w_dn_shared=w_dn_sh)
        tp.cuda.synchronize()
    assert moe_bf._topk_ids.cpu().tolist() == ref_ids.cpu().tolist()
    assert (moe_bf._topk_weights - ref_w).abs().max().item() < 5e-3
    assert (y_bf.float() - y_ref_bf.float()).abs().max().item() / max(y_ref_bf.float().abs().max().item(), 1.0) < 2e-2
    assert getattr(moe_bf.last_compiled_kernel, "n_spills", 0) == 0

    # W4A16 INT4 Sparse MoE + Shared Expert
    gu_q, gu_s = quantize_pack_w4a16_3d(w_gu)
    dn_q, dn_s = quantize_pack_w4a16_3d(w_dn)
    sh_gu_q, sh_gu_s = quantize_pack_w4a16(w_gu_sh)
    sh_dn_q, sh_dn_s = quantize_pack_w4a16(w_dn_sh)
    gu_dq = dequantize_w4a16(gu_q.reshape(E * 2 * Im, H // 2), gu_s.reshape(E * 2 * Im, H // 128)).reshape(E, 2 * Im, H)
    dn_dq = dequantize_w4a16(dn_q.reshape(E * H, Im // 2), dn_s.reshape(E * H, Im // 128)).reshape(E, H, Im)
    sh_gu_dq, sh_dn_dq = dequantize_w4a16(sh_gu_q, sh_gu_s), dequantize_w4a16(sh_dn_q, sh_dn_s)

    moe_w4 = PersistentDecodeMoELayer_W4A16(cfg)
    with tp.inference_mode():
        y_ref_w4, _, _ = ref_moe(gu_dq, dn_dq, sh_gu_dq, sh_dn_dq)
        y_w4 = moe_w4(
            x, w_router, gu_q, gu_s, dn_q, dn_s,
            rms_w=rms_w, w_gu_q_shared=sh_gu_q, w_gu_s_shared=sh_gu_s,
            w_dn_q_shared=sh_dn_q, w_dn_s_shared=sh_dn_s,
        )
        tp.cuda.synchronize()
    assert moe_w4._topk_ids.cpu().tolist() == ref_ids.cpu().tolist()
    assert (y_w4.float() - y_ref_w4.float()).abs().max().item() / max(y_ref_w4.float().abs().max().item(), 1.0) < 2.5e-2
    assert getattr(moe_w4.last_compiled_kernel, "n_spills", 0) == 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_autotuned_swiglu_and_none_bias_elevation():
    from tensorplay.compiler.backends.stax.programs import fused_swiglu_gemm

    # Non-multiple-of-64 H tests EVEN_K=False masking path cleanly.
    x_odd = tp.randn(80, 160, dtype=tp.bfloat16, device="cuda") * 0.5
    w_odd = tp.randn(2 * 192, 160, dtype=tp.bfloat16, device="cuda") * 0.05
    with tp.inference_mode():
        gu_ref = F.linear(x_odd, w_odd)
        y_ref = F.silu(gu_ref[:, :192]) * gu_ref[:, 192:]
        y_auto = fused_swiglu_gemm(x_odd, w_odd, autotune=True)
        y_man = fused_swiglu_gemm(x_odd, w_odd, block_m=64, block_n=64, block_k=64, autotune=False)
        tp.cuda.synchronize()
    scale = max(y_ref.float().abs().max().item(), 1.0)
    assert (y_auto.float() - y_ref.float()).abs().max().item() / scale < 2e-2
    assert (y_man.float() - y_ref.float()).abs().max().item() / scale < 2e-2

    # 5-arg runtime-alias signature with explicit None biases elevates cleanly.
    H, I = 1024, 3072
    w_gu = tp.nn.Parameter(tp.randn(2 * I, H, dtype=tp.bfloat16, device="cuda") * 0.02, requires_grad=True)
    w_dn = tp.nn.Parameter(tp.randn(H, I, dtype=tp.bfloat16, device="cuda") * 0.02, requires_grad=True)

    def functional_mlp(x, gu_w, gu_b, dn_w, dn_b):
        h = F.linear(x, gu_w, gu_b)
        g, u = h[:, :I], h[:, I:]
        return F.linear((g * g.sigmoid()) * u, dn_w, dn_b)

    compiled = tp.compile(
        functional_mlp,
        backend="stax",
        strict_native=True,
        options={"stax.megakernel": True},
    )
    x = tp.randn(64, H, dtype=tp.bfloat16, device="cuda") * 0.5
    with tp.inference_mode():
        ref = functional_mlp(x, w_gu, None, w_dn, None)
        out = compiled(x, w_gu, None, w_dn, None)
        tp.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max().item() / max(ref.float().abs().max().item(), 1.0) < 2e-2


# ---------------------------------------------------------------------------
# 11. Wave-4 tests: SharedScratchPool, Checkpoint Resume, Auto MoE/TF, Multi-DSL,
#     Multi-Stream/PDL DAG, DTensor Mesh SBP, tp-opt Lease/Worktree, Zero-Python C11 .play
# ---------------------------------------------------------------------------

def test_shared_workspace_allocator_and_dtensor_mesh_sbp():
    from tensorplay.compiler.backends.stax.programs import (
        MeshPlacement,
        SBPBroadcast,
        SBPPartial,
        SBPSplit,
        sbp_from_dtensor_placements,
        sbp_to_dtensor_placements,
    )
    from tensorplay.compiler.backends.stax.runtime.pooled_allocator import (
        alloc_shared_workspace,
        shared_workspace_pool_stats,
    )
    from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard

    dev = "cuda" if tp.cuda.is_available() else "cpu"
    v_small = alloc_shared_workspace(0, (32, 64), (64, 1), tp.float32, dev, pool_key="ut_wave4_pool")
    v_large = alloc_shared_workspace(0, (64, 128), (128, 1), tp.float32, dev, pool_key="ut_wave4_pool")
    v_small_again = alloc_shared_workspace(0, (32, 64), (64, 1), tp.float32, dev, pool_key="ut_wave4_pool")
    assert v_large.data_ptr() == v_small_again.data_ptr()
    stats = shared_workspace_pool_stats()
    assert any(k.endswith(":ut_wave4_pool") and cap >= 64 * 128 * 4 for k, cap in stats.items())

    # DTensor placement <-> SBP roundtrip & DeviceMesh lift
    places = (Replicate(), Shard(1), Partial("sum"))
    sbps = sbp_from_dtensor_placements(places)
    assert isinstance(sbps[0], SBPBroadcast)
    assert isinstance(sbps[1], SBPSplit) and sbps[1].dim == 1
    assert isinstance(sbps[2], SBPPartial)
    assert sbp_to_dtensor_placements(sbps) == places

    class _FakeMesh:
        shape = (2, 4)
        mesh_dim_names = ("dp", "tp")

    mp = MeshPlacement.from_device_mesh(_FakeMesh(), topology=get_target_spec("nvidia-sm90").topology)
    assert mp.format_spec() == "dtyx=2x4x8x16/ncbb"
    assert mp.chip_count() == 8


def test_tp_opt_gpu_lease_worktree_and_zero_python_c11_play(tmp_path: Path):
    import json
    import shutil
    import subprocess
    from tensorplay.compiler.backends.stax.codegen.edge_cpp import (
        EdgeCppQ4Runner,
        compile_edge_cpp_swiglu_q4_0,
        quantize_pack_q4_0_numpy,
    )
    from tools.tp_opt import FileGpuLease, GitWorktreeSandbox

    # Verify FileGpuLease acquire/release cleanly.
    with FileGpuLease(0, lease_dir=tmp_path / "leases", owner="pytest") as lease:
        assert lease.lease_path.is_file()
        assert lease.metadata["owner"] == "pytest"

    # Verify GitWorktreeSandbox creates & removes an isolated detached worktree.
    repo_root = Path(__file__).resolve().parents[2]
    wt_dir = tmp_path / "wt_sandbox"
    if (repo_root / ".git").exists():
        with GitWorktreeSandbox(repo_root, wt_dir) as wt:
            assert (wt / "CMakeLists.txt").is_file()
    else:
        mini_repo = tmp_path / "mini_repo"
        mini_repo.mkdir()
        (mini_repo / "README.txt").write_text("tp-opt sandbox test\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=str(mini_repo), check=True)
        subprocess.run(
            ["git", "-c", "user.name=tp", "-c", "user.email=tp@local", "add", "README.txt"],
            cwd=str(mini_repo),
            check=True,
        )
        subprocess.run(
            ["git", "-c", "user.name=tp", "-c", "user.email=tp@local", "commit", "-q", "-m", "init"],
            cwd=str(mini_repo),
            check=True,
        )
        with GitWorktreeSandbox(mini_repo, wt_dir) as wt:
            assert (wt / "README.txt").is_file()
    assert not wt_dir.exists()

    # Verify CLI `python3 -m tensorplay.export.play verify` AND pure zero-Python C11 execution via libp10.so!
    H, I = 128, 256
    art = compile_edge_cpp_swiglu_q4_0(H, I, output_dir=tmp_path / "edge", openmp=True)
    runner_py = EdgeCppQ4Runner(art)
    rng = np.random.default_rng(77)
    x = rng.standard_normal((H,), dtype=np.float32)
    rw = rng.standard_normal((H,), dtype=np.float32) * 0.1 + 1.0
    w_gu = rng.standard_normal((2 * I, H), dtype=np.float32) * 0.05
    w_dn = rng.standard_normal((H, I), dtype=np.float32) * 0.05
    gu_q, gu_s = quantize_pack_q4_0_numpy(w_gu)
    dn_q, dn_s = quantize_pack_q4_0_numpy(w_dn)
    y_py = runner_py(x, rw, gu_q, gu_s, dn_q, dn_s)

    play_path = tmp_path / "edge_q4_v2.play"
    save_multi_bucket_play(
        play_path,
        model_name="edge_q4_test",
        weights={
            "rms_w": rw.tobytes(),
            "w_gu_q": gu_q.tobytes(),
            "w_gu_s": gu_s.tobytes(),
            "w_dn_q": dn_q.tobytes(),
            "w_dn_s": dn_s.tobytes(),
        },
        buckets={"decode_1": {"tokens": 1, "quantization": "q4_0"}},
        shared_pool_bytes=art.scratch_bytes,
        target_artifacts={
            f"cpu:{art.isa_tag}:q4_0": {
                "symbol": art.symbol,
                "binary_bytes": art.library_path.read_bytes(),
                "quantization": "q4_0",
            },
        },
        native_constant_order=("rms_w", "w_gu_q", "w_gu_s", "w_dn_q", "w_dn_s"),
        native_input_shapes=((H,),),
        native_output_shapes=((H,),),
    )

    cli_proc = subprocess.run(
        ["python3", "-m", "tensorplay.export.play", "verify", str(play_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_json = json.loads(cli_proc.stdout)
    assert cli_json["ok"] is True
    assert cli_json["result"]["abi_contract_verified"] is True

    libp10 = repo_root / "tensorplay" / "lib" / "libp10.so"
    play_cpp = repo_root / "p10" / "src" / "PlayRuntime.cpp"
    link_lib_dir: Path | None = None
    link_flag: str | None = None
    if shutil.which("gcc"):
        if libp10.is_file():
            try:
                import ctypes

                if hasattr(ctypes.CDLL(str(libp10)), "tp_play_open"):
                    link_lib_dir = libp10.parent
                    link_flag = "-lp10"
            except OSError:
                pass
        if link_flag is None and play_cpp.is_file() and shutil.which("g++"):
            standalone_so = tmp_path / "libtp_play_standalone.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    f"-I{repo_root / 'p10' / 'include'}",
                    str(play_cpp),
                    "-ldl",
                    "-o",
                    str(standalone_so),
                ],
                check=True,
            )
            link_lib_dir = standalone_so.parent
            link_flag = "-ltp_play_standalone"
    if link_lib_dir is not None and link_flag is not None:
        x_bin = tmp_path / "x.bin"
        y_bin = tmp_path / "y.bin"
        x_bin.write_bytes(x.tobytes())
        c_src = tmp_path / "play_c11_runner.c"
        c_src.write_text(
            r'''
#include "tensorplay/play/c_api.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char** argv) {
    TP_PlayOpenOptions opts = {0};
    opts.struct_size = sizeof(TP_PlayOpenOptions);
    opts.device_preference = TP_PLAY_DEVICE_CPU;
    opts.verify_crc32 = 1;
    TP_PlayHandle h = NULL;
    if (tp_play_open(argv[1], &opts, &h) != TP_PLAY_OK) return 2;
    TP_PlayInfo info = {0};
    tp_play_get_info(h, &info);
    if (!info.zero_copy_mmap || info.num_constants != 5) return 3;
    int H = atoi(argv[4]);
    float* x = (float*)malloc((size_t)H * sizeof(float));
    float* y = (float*)calloc((size_t)H, sizeof(float));
    FILE* fx = fopen(argv[2], "rb");
    if (fread(x, sizeof(float), (size_t)H, fx) != (size_t)H) return 4;
    fclose(fx);
    const void* ins[1] = { x };
    void* outs[1] = { y };
    if (tp_play_run(h, ins, outs, NULL, NULL) != TP_PLAY_OK) return 5;
    FILE* fy = fopen(argv[3], "wb");
    fwrite(y, sizeof(float), (size_t)H, fy);
    fclose(fy);
    free(x); free(y);
    tp_play_close(h);
    return 0;
}
''',
            encoding="utf-8",
        )
        exe = tmp_path / "play_c11_runner"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O2",
                f"-I{repo_root / 'p10' / 'include'}",
                str(c_src),
                f"-L{link_lib_dir}",
                f"-Wl,-rpath,{link_lib_dir}",
                link_flag,
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe), str(play_path), str(x_bin), str(y_bin), str(H)], check=True)
        y_c11 = np.frombuffer(y_bin.read_bytes(), dtype=np.float32)
        np.testing.assert_array_equal(y_c11, y_py)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_checkpoint_resume_auto_moe_transformer_and_concurrent_dag(tmp_path: Path):
    import math
    from tensorplay.compiler.backends.stax.programs import (
        ConcurrentProgramExecutor,
        PersistentDecodeMLP,
        ProgramNode,
    )
    from tools.tp_opt import CandidateVariant, run_autonomous_opt_loop

    # 1. Checkpoint stop_after -> with_override -> resume
    H, I = 1024, 3072
    x = tp.randn(1, H, device="cuda", dtype=tp.bfloat16)
    w_gu = tp.nn.Parameter(tp.randn(2 * I, H, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)
    w_dn = tp.nn.Parameter(tp.randn(H, I, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)

    def mlp_fn(inp, gu, dn):
        h = F.linear(inp, gu)
        return F.linear(F.silu(h[:, :I]) * h[:, I:], dn)

    stopped = None
    try:
        with CheckpointSession(region_name="w4_resume", stop_after="captured"):
            c1 = tp.compile(mlp_fn, backend="stax", strict_native=True, options={"stax.megakernel": True})
            with tp.inference_mode():
                c1(x, w_gu, w_dn)
    except CheckpointStopRequested as exc:
        stopped = exc.checkpoint
    assert stopped is not None
    edited = stopped.with_override(selection_overrides={"megakernel_elevation": "standard"})
    with CheckpointSession.resume(edited) as sess_r:
        c2 = tp.compile(mlp_fn, backend="stax", strict_native=True, options={"stax.megakernel": True})
        with tp.inference_mode():
            y_r = c2(x, w_gu, w_dn)
            tp.cuda.synchronize()
    assert tuple(y_r.shape) == (1, H)
    assert sess_r.checkpoints["scheduled"].selections[0].chosen == "standard"
    assert sess_r.checkpoints["scheduled"].selections[0].overridden is True

    # 2. Automatic Sparse MoE elevation via tp.compile
    Im, E, K = 512, 16, 4
    rw = tp.nn.Parameter(tp.ones(H, device="cuda", dtype=tp.bfloat16), requires_grad=True)
    wr = tp.nn.Parameter(tp.randn(E, H, device="cuda", dtype=tp.bfloat16) * 0.1, requires_grad=True)
    wgu_e = tp.nn.Parameter(tp.randn(E, 2 * Im, H, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)
    wdn_e = tp.nn.Parameter(tp.randn(E, H, Im, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)

    def moe_fn(inp, r_w, r_proj, gu_e, dn_e):
        xf = inp.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * r_w
        probs = F.softmax(F.linear(xn, r_proj).float().view(-1), dim=-1)
        top_w, top_i = tp.topk(probs, K, dim=-1)
        top_w = top_w / top_w.sum()
        h_gu = tp.einsum("bh,kih->ki", xn.float(), gu_e[top_i].float())
        h = F.silu(h_gu[:, :Im]) * h_gu[:, Im:]
        outs = tp.einsum("ki,khi->kh", h, dn_e[top_i].float())
        return ((outs * top_w.unsqueeze(-1)).sum(dim=0, keepdim=True) + inp.float()).to(tp.bfloat16)

    with CheckpointSession(region_name="w4_auto_moe") as sess_m:
        c_moe = tp.compile(moe_fn, backend="stax", strict_native=True, options={"stax.megakernel": True})
        with tp.inference_mode():
            y_m_ref = moe_fn(x, rw, wr, wgu_e, wdn_e)
            y_m = c_moe(x, rw, wr, wgu_e, wdn_e)
            tp.cuda.synchronize()
    assert sess_m.checkpoints["scheduled"].selections[0].chosen == "persistent_sparse_moe"
    assert (y_m.float() - y_m_ref.float()).abs().max().item() / max(y_m_ref.float().abs().max().item(), 1.0) < 2e-2

    # 3. Automatic 14-op GQA Transformer Layer elevation via tp.compile
    Hq, Hkv, D = 16, 8, 64
    n1 = tp.nn.Parameter(tp.ones(H, device="cuda", dtype=tp.bfloat16), requires_grad=True)
    n2 = tp.nn.Parameter(tp.ones(H, device="cuda", dtype=tp.bfloat16), requires_grad=True)
    wqkv = tp.nn.Parameter(tp.randn((Hq + 2 * Hkv) * D, H, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)
    wo = tp.nn.Parameter(tp.randn(H, Hq * D, device="cuda", dtype=tp.bfloat16) * 0.02, requires_grad=True)
    cos = tp.cos(tp.arange(D // 2, device="cuda", dtype=tp.float32) * 0.1).to(tp.bfloat16)
    sin = tp.sin(tp.arange(D // 2, device="cuda", dtype=tp.float32) * 0.1).to(tp.bfloat16)
    kc0 = tp.randn(128, Hkv, D, device="cuda", dtype=tp.bfloat16) * 0.1
    vc0 = tp.randn(128, Hkv, D, device="cuda", dtype=tp.bfloat16) * 0.1

    def tf_fn(inp, n1_w, w_qkv, cv, sv, kc, vc, w_o, n2_w, gu, dn, pos):
        xf = inp.float()
        x1 = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * n1_w
        qkv = F.linear(x1, w_qkv).view(-1)
        q = qkv[: Hq * D].view(Hq, D).float()
        k = qkv[Hq * D : (Hq + Hkv) * D].view(Hkv, D).float()
        v = qkv[(Hq + Hkv) * D :].view(Hkv, D)
        half = D // 2
        cf, sf = cv.float(), sv.float()
        q_rot = tp.cat([q[:, :half] * cf - q[:, half:] * sf, q[:, half:] * cf + q[:, :half] * sf], dim=-1).to(tp.bfloat16)
        k_rot = tp.cat([k[:, :half] * cf - k[:, half:] * sf, k[:, half:] * cf + k[:, :half] * sf], dim=-1).to(tp.bfloat16)
        kc[pos] = k_rot
        vc[pos] = v
        k_seq = kc[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq // Hkv, dim=0).float()
        v_seq = vc[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq // Hkv, dim=0).float()
        probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / (D ** 0.5), dim=-1)
        attn = tp.bmm(probs, v_seq).squeeze(1).reshape(1, Hq * D).to(tp.bfloat16)
        xm = inp + F.linear(attn, w_o)
        xmf = xm.float()
        x2 = (xmf * tp.rsqrt((xmf * xmf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * n2_w
        h = F.linear(x2, gu)
        return xm + F.linear(F.silu(h[:, :I]) * h[:, I:], dn)

    kc_a, vc_a = kc0.clone(), vc0.clone()
    kc_b, vc_b = kc0.clone(), vc0.clone()
    with CheckpointSession(region_name="w4_auto_tf") as sess_t:
        c_tf = tp.compile(tf_fn, backend="stax", strict_native=True, options={"stax.megakernel": True})
        with tp.inference_mode():
            y_t_ref = tf_fn(x, n1, wqkv, cos, sin, kc_a, vc_a, wo, n2, w_gu, w_dn, 31)
            y_t = c_tf(x, n1, wqkv, cos, sin, kc_b, vc_b, wo, n2, w_gu, w_dn, 31)
            tp.cuda.synchronize()
    assert sess_t.checkpoints["scheduled"].selections[0].chosen == "persistent_transformer_14op"
    assert (y_t.float() - y_t_ref.float()).abs().max().item() / max(y_t_ref.float().abs().max().item(), 1.0) < 2e-2

    # 4. Concurrent multi-stream CUDA DAG + symmetric SM90 PDL
    dag = ConcurrentProgramExecutor(
        [
            ProgramNode("n0", (), grid=(16, 1, 1), num_warps=4, registers_per_thread=48),
            ProgramNode("l", ("n0",), grid=(16, 1, 1), num_warps=4, registers_per_thread=48),
            ProgramNode("r", ("n0",), grid=(16, 1, 1), num_warps=4, registers_per_thread=48),
            ProgramNode("j", ("l", "r"), grid=(16, 1, 1), num_warps=4, registers_per_thread=48),
        ],
        topology=get_target_spec("nvidia-sm90").topology,
        pdl_supported=True,
    )
    xg = tp.randn(64, 64, device="cuda", dtype=tp.float32)
    out_dag = dag.execute(
        {
            "n0": lambda d: xg * 2.0,
            "l": lambda d: d["n0"] + 1.0,
            "r": lambda d: d["n0"] - 3.0,
            "j": lambda d: d["l"] + d["r"],
        }
    )
    tp.cuda.synchronize()
    assert tp.allclose(out_dag["j"], (xg * 2.0 + 1.0) + (xg * 2.0 - 3.0), atol=1e-5)
    assert sum(p.pdl_wait for p in dag.pdl_plan) == sum(p.pdl_launch_dependents for p in dag.pdl_plan) > 0

    # 5. Live autonomous tp-opt closed loop with FileGpuLease & CUBIN SASS audit
    runner_m = PersistentDecodeMLP(H, I, has_rmsnorm=False, has_residual=False, waves_per_sm=4)
    opt_rep = run_autonomous_opt_loop(
        workdir=tmp_path / "tp_opt_ut",
        workload_name="ut_swiglu_b1",
        baseline_fn=lambda: mlp_fn(x, w_gu, w_dn),
        candidates=[
            CandidateVariant(
                "mega_b1",
                "single-launch cooperative decode MLP",
                lambda: runner_m(x, w_gu, w_dn),
                lambda: runner_m.last_compiled_kernel,
            )
        ],
        warmup=5,
        iters_per_run=10,
        num_runs=3,
    )
    assert opt_rep["generalization_gate_passed"] is True
    assert opt_rep["trials"][0]["numerics_ok"] is True
    assert opt_rep["trials"][0]["sass"]["stack_frame_bytes"] == 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_multi_dsl_tilelang_cutedsl_and_tle_templates():
    import ast
    from tensorplay.compiler.backends.stax.kernel_providers import (
        HAS_CUTEDSL,
        HAS_TILELANG,
        cutedsl_silu_and_mul,
        emit_cutedsl_sm90_wgmma_template,
        emit_tle_moe_align_source,
        emit_tle_pipelined_attention_source,
        emit_tle_remote_allreduce_source,
        tilelang_bf16_gemm,
        tilelang_swiglu_gemm,
    )

    for src in (
        emit_tle_moe_align_source(64),
        emit_tle_pipelined_attention_source(128),
        emit_tle_remote_allreduce_source(4),
        emit_cutedsl_sm90_wgmma_template(),
    ):
        ast.parse(src)

    if HAS_TILELANG:
        a = tp.randn(128, 256, device="cuda", dtype=tp.bfloat16) * 0.5
        b = tp.randn(256, 256, device="cuda", dtype=tp.bfloat16) * 0.5
        c_tl = tilelang_bf16_gemm(a, b)
        tp.cuda.synchronize()
        c_ref = F.linear(a, b)
        assert (c_tl.float() - c_ref.float()).abs().max().item() / max(c_ref.float().abs().max().item(), 1.0) < 2e-2

        w_gu = tp.randn(512, 256, device="cuda", dtype=tp.bfloat16) * 0.2
        s_tl = tilelang_swiglu_gemm(a, w_gu)
        tp.cuda.synchronize()
        gu_ref = F.linear(a, w_gu)
        s_ref = F.silu(gu_ref[:, :256]) * gu_ref[:, 256:]
        assert (s_tl.float() - s_ref.float()).abs().max().item() / max(s_ref.float().abs().max().item(), 1.0) < 2e-2

    if HAS_CUTEDSL:
        g = tp.randn(64, 256, device="cuda", dtype=tp.bfloat16)
        u = tp.randn(64, 256, device="cuda", dtype=tp.bfloat16)
        y_c = cutedsl_silu_and_mul(g, u)
        tp.cuda.synchronize()
        y_ref = F.silu(g) * u
        assert (y_c.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1.0) < 2e-2



