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
            probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / math.sqrt(D), dim=-1)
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

