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
