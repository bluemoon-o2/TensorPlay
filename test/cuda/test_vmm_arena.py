import pytest
import tensorplay as tp

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="VMMArena requires CUDA"
)


def _arena(chunks: int = 8, device: int = 0) -> tp.cuda.VMMArena:
    # Reserve in chunk units so the test works on any VMM granularity.
    probe = tp.cuda.VMMArena(device, 4)
    chunk = probe.chunk_size
    del probe
    return tp.cuda.VMMArena(device, chunks * chunk)


def test_default_reservation_is_aligned_to_vmm_granularity():
    probe = tp.cuda.VMMArena(0, 4)
    chunk = probe.chunk_size
    del probe
    # The device's reported memory size need not be a multiple of the VMM
    # allocation granularity; the default reservation still has to be.
    arena = tp.cuda.VMMArena(0, 0)
    try:
        assert arena.reserved_bytes > 0
        assert arena.reserved_bytes % chunk == 0
    finally:
        arena.unmap_all()


def test_named_regions_have_fixed_non_overlapping_addresses():
    arena = _arena(8)
    assert arena.device == 0
    assert arena.chunk_size >= 4096
    assert arena.reserved_bytes == 8 * arena.chunk_size
    assert arena.base % arena.chunk_size == 0

    weights = arena.add_region("weights", 3 * arena.chunk_size)
    kv = arena.add_region("kv", 4 * arena.chunk_size)

    assert weights.info.size == 3 * arena.chunk_size
    assert kv.info.size == 4 * arena.chunk_size
    assert weights.base >= arena.base
    assert kv.base >= weights.base + weights.size
    assert arena.used_bytes == 7 * arena.chunk_size
    assert [info.name for info in arena.regions()] == ["weights", "kv"]

    # Re-allocating physical pages never moves the virtual addresses.
    base_before = (weights.base, kv.base)
    weights.map()
    assert (weights.base, kv.base) == base_before
    weights.unmap()
    assert (weights.base, kv.base) == base_before
    arena.unmap_all()

    with pytest.raises(ValueError):
        arena.add_region("weights", arena.chunk_size)
    with pytest.raises(ValueError):
        arena.add_region("empty", 0)
    with pytest.raises(ValueError):
        arena.add_region("oversized", 32 * arena.chunk_size)


def test_map_and_unmap_track_physical_chunks():
    arena = _arena(6)
    chunk = arena.chunk_size
    region = arena.add_region("kv", 4 * chunk)
    assert region.mapped_bytes == 0
    assert not region.is_mapped()

    info = region.map()
    assert info.fully_mapped
    assert info.mapped_chunks == 4
    assert info.mapped_bytes == 4 * chunk
    assert region.info.mapped_bytes == 4 * chunk

    # Mapping a subrange is chunk-granular and idempotent.
    partial = region.map(chunk, chunk)
    assert partial.mapped_chunks == 4
    region.unmap(chunk * 2, chunk)
    info = region.info
    assert info.mapped_chunks == 3
    assert not region.is_mapped(chunk * 2, chunk)
    assert region.is_mapped(0, chunk * 2)
    assert region.is_mapped(chunk * 3, chunk)

    with pytest.raises(ValueError):
        region.map(1)
    with pytest.raises(ValueError):
        region.map(0, chunk + 1)
    with pytest.raises(ValueError):
        region.map(4 * chunk, chunk)
    with pytest.raises(ValueError):
        arena.region("missing")


def test_region_tensor_views_are_zero_copy_and_survive_remap():
    arena = _arena(4)
    chunk = arena.chunk_size
    region = arena.add_region("weights", 2 * chunk)
    region.map()

    source = tp.arange(16, dtype=tp.float32).reshape(4, 4)
    view = region.tensor((4, 4), tp.float32)
    assert view.data_ptr() == region.base
    view.copy_(source)
    assert tp.equal(view.cpu(), source)

    # A second view at a byte offset shares the region's fixed address space.
    part = region.tensor((2, 2), tp.float32, offset=16)
    assert part.data_ptr() == region.base + 16
    expected = tp.arange(16, dtype=tp.float32).reshape(4, 4)[:2, :2]
    part.copy_(expected)
    check = region.tensor((2, 2), tp.float32, offset=16)
    assert tp.equal(check.cpu(), expected)

    # Raw byte staging and CPU tensor round trips address the same bytes.
    payload = bytes(range(64))
    region.copy_from_host(64, payload)
    assert region.copy_to_host(64, 64) == payload

    base = region.base
    region.unmap()
    assert region.mapped_bytes == 0
    region.map()
    assert region.base == base
    fresh = region.tensor((4, 4), tp.float32)
    fresh.copy_(source * 2)
    assert tp.equal(fresh.cpu(), source * 2)


def test_virtual_tensor_view_spans_unmapped_chunks_for_paged_pools():
    arena = _arena(4)
    chunk = arena.chunk_size
    region = arena.add_region("pages", 2 * chunk)
    with pytest.raises(RuntimeError):
        region.tensor((8,), tp.float32)

    # A pool view can be created before any physical chunk is mapped; only the
    # pages a caller actually touches need to be resident.
    view = region.tensor((8,), tp.float32, require_mapped=False)
    assert view.data_ptr() == region.base
    assert region.mapped_bytes == 0
    region.map(0, chunk)
    source = tp.arange(8, dtype=tp.float32)
    view.copy_(source)
    assert tp.equal(view.cpu(), source)
    region.unmap(0, chunk)
    assert region.mapped_bytes == 0
    # The view keeps the same virtual address across the remap.
    assert view.data_ptr() == region.base
    region.map(0, chunk)
    fresh = region.tensor((8,), tp.float32)
    fresh.copy_(source * 3)
    assert tp.equal(view.cpu(), source * 3)
    arena.unmap_all()


def test_storage_view_requires_mapped_bytes_and_keeps_arena_alive():
    arena = _arena(4)
    chunk = arena.chunk_size
    region = arena.add_region("weights", chunk)
    with pytest.raises(RuntimeError):
        region.tensor((4,), tp.float32)
    region.map()
    tensor = region.tensor((4,), tp.float32)
    expected = tp.tensor([1.0, 2.0, 3.0, 4.0], device="cuda:0")
    tensor.copy_(expected)
    assert tp.equal(tensor, expected)
    with pytest.raises(ValueError):
        region.storage(0, chunk + 1)
    with pytest.raises(ValueError):
        region.tensor((4,), tp.float32, offset=3)

    # The tensor storage owns the VMM backing, so dropping the Python arena
    # wrapper must not free the mapping out from under it.
    del arena
    assert float(tensor.sum().item()) == 10.0
    del tensor


def test_arena_context_manager_unmaps_regions():
    arena = _arena(4)
    chunk = arena.chunk_size
    with arena:
        region = arena.add_region("weights", chunk)
        region.map()
        assert region.mapped_bytes == chunk
    assert arena.region("weights").mapped_bytes == 0


@pytest.mark.skipif(
    tp.cuda.device_count() < 2, reason="two CUDA devices are required"
)
def test_arena_regions_are_independent_per_device():
    original = tp.cuda.current_device()
    arenas = []
    try:
        for device in (0, 1):
            with tp.cuda.device(device):
                probe = tp.cuda.VMMArena(device, 4)
                chunk = probe.chunk_size
                del probe
                arena = tp.cuda.VMMArena(device, 4 * chunk)
                region = arena.add_region("weights", 2 * chunk)
                region.map()
                tensor = region.tensor((8,), tp.float32)
                tensor.copy_(tp.arange(8, dtype=tp.float32) + device * 100)
                assert tensor.device.index == device
                assert float(tensor.sum().item()) == 28.0 + device * 800.0
                expected = tp.arange(8, dtype=tp.float32) + device * 100
                assert tp.equal(tensor.cpu(), expected)
                arenas.append(arena)
        assert arenas[0].device == 0 and arenas[1].device == 1
        assert arenas[0].base != arenas[1].base
    finally:
        for arena in arenas:
            arena.unmap_all()
        tp.cuda.set_device(original)


def test_unified_vmm_pool_cross_pool_handoff_arena_to_allocator():
    import tensorplay.cuda.memory as cuda_mem

    tp.cuda.empty_cache()
    tp.cuda.set_vmm_pool_limit(256 * 1024 * 1024, 0)
    tp.cuda.reset_vmm_pool_stats(0)
    cuda_mem._set_allocator_settings("expandable_segments:True")
    try:
        arena = _arena(40)
        chunk = arena.chunk_size
        kv_bytes = 32 * chunk  # 64 MiB on 2 MiB VMM granularity
        kv = arena.add_region("kv_sleep_wake", kv_bytes)
        kv.map()
        assert kv.mapped_bytes == kv_bytes

        # Sleep KV cache: recycle live physical chunks into the unified pool.
        kv.unmap(recycle=True)
        assert kv.mapped_bytes == 0
        st_sleep = tp.cuda.vmm_pool_stats(0)
        assert st_sleep.cached_chunks >= 32
        assert st_sleep.cached_bytes >= kv_bytes

        # Wake training/activation tensor in CUDAAllocator expandable segments:
        # must stitch all 32 recycled KV physical chunks with zero cuMemCreate calls.
        tp.cuda.reset_vmm_pool_stats(0)
        act = tp.full((kv_bytes // 4,), 3.5, dtype=tp.float32, device="cuda:0")
        st_handoff = tp.cuda.vmm_pool_stats(0)
        assert st_handoff.pool_hits == 32
        assert st_handoff.cross_pool_stitches == 32
        assert st_handoff.pool_misses == 0
        assert float(act[:8].sum().item()) == pytest.approx(28.0)

        # Release activation tensor & verify empty_cache() trims pool back to 0.
        del act
        tp.cuda.empty_cache()
        st_drained = tp.cuda.vmm_pool_stats(0)
        assert st_drained.cached_bytes == 0
        assert st_drained.cached_chunks == 0
        arena.unmap_all()
    finally:
        cuda_mem._set_allocator_settings("expandable_segments:False")
        tp.cuda.set_vmm_pool_limit(0, 0)
        tp.cuda.empty_cache()


def test_expandable_vmm_virtual_defrag_eliminates_checkerboard_oom():
    import tensorplay.cuda.memory as cuda_mem

    total_vram = tp.cuda.get_device_properties(0).total_memory
    # Cap allocator to ~640 MiB so checkerboard fragmentation (240 MiB live +
    # 384 MiB fragmented holes) cannot fit a 300 MiB contiguous tensor without
    # virtual defragmentation stitching.
    cap_bytes = 640 * 1024 * 1024
    frac = min(0.95, cap_bytes / float(total_vram))

    def _run_checkerboard(expandable: bool):
        tp.cuda.empty_cache()
        tp.cuda.set_per_process_memory_fraction(1.0, 0)
        cuda_mem._set_allocator_settings(
            f"expandable_segments:{'True' if expandable else 'False'}"
        )
        tp.cuda.set_per_process_memory_fraction(frac, 0)
        tp.cuda.reset_vmm_pool_stats(0)
        anchors = []
        holes = []
        try:
            # Interleave 16 MiB temporary blocks with 4 MiB live anchors:
            # 24 * (16 + 4) = 480 MiB total (96 MiB live, 384 MiB freed in
            # 24 non-contiguous 16 MiB holes).
            for i in range(24):
                holes.append(tp.empty((4 * 1024 * 1024,), dtype=tp.float32, device="cuda:0"))
                anchors.append(
                    tp.full((1024 * 1024,), float(i + 1), dtype=tp.float32, device="cuda:0")
                )
            holes.clear()
            # Request a single contiguous 300 MiB tensor.
            big = tp.full((75 * 1024 * 1024,), 7.0, dtype=tp.float32, device="cuda:0")
            assert float(big[:4].sum().item()) == pytest.approx(28.0)
            # All 24 live anchors must remain untouched.
            assert float(anchors[0][0].item()) == pytest.approx(1.0)
            assert float(anchors[-1][0].item()) == pytest.approx(24.0)
            st = tp.cuda.vmm_pool_stats(0)
            del big
            return True, st
        except RuntimeError:
            return False, tp.cuda.vmm_pool_stats(0)
        finally:
            holes.clear()
            anchors.clear()
            tp.cuda.set_per_process_memory_fraction(1.0, 0)
            cuda_mem._set_allocator_settings("expandable_segments:False")
            tp.cuda.empty_cache()

    ok_vmm, st_vmm = _run_checkerboard(expandable=True)
    assert ok_vmm, "expandable VMM virtual defrag must succeed without OOM"
    # Verify Tier-1 zero-syscall virtual defrag recycled & stitched 2 MiB chunks.
    assert st_vmm.chunks_recycled > 0
    assert st_vmm.pool_hits > 0
