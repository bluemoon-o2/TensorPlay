"""Tests for the virtual-memory-backed paged KV cache.

The cache keeps one fixed virtual address per pool, maps physical chunks only
for pages that are in use, and lets callers suspend/resume the cache by
snapshotting live pages to host memory and releasing the physical chunks.
These tests cover the cache protocol, sparse residency, paged attention against
a float64 dense reference, and CUDA Graph replay across suspend/resume and
newly allocated pages.
"""

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.nn.cache import VMMPagedCache, VMMPrefixCache


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="VMMPagedCache requires CUDA")


def _dense_reference(q, k, v, *, scale=None, causal=False, softcap=None):
    """Float64 dense attention with the flash bottom-right causal diagonal."""
    q = q.astype(np.float64)
    k = k.astype(np.float64)
    v = v.astype(np.float64)
    batch, heads_q, seq_q, dim = q.shape
    _, heads_k, seq_k, _ = k.shape
    group = heads_q // heads_k
    factor = 1.0 / np.sqrt(dim) if scale is None else float(scale)
    out = np.zeros_like(q)
    for row in range(batch):
        k_row = np.repeat(k[row], group, axis=0)
        v_row = np.repeat(v[row], group, axis=0)
        scores = np.matmul(q[row], np.swapaxes(k_row, 1, 2)) * factor
        if softcap is not None and softcap > 0.0:
            scores = softcap * np.tanh(scores / softcap)
        if causal:
            q_rows = np.arange(seq_q, dtype=np.float64)[:, None]
            k_cols = np.arange(seq_k, dtype=np.float64)[None, :]
            offset = float(seq_k - seq_q)
            scores = np.where(k_cols <= q_rows + offset, scores, -np.inf)
        top = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - top)
        total = weights.sum(axis=-1, keepdims=True)
        probs = np.where(total > 0, weights / np.where(total > 0, total, 1.0), 0.0)
        out[row] = np.matmul(probs, v_row)
    return out


def _dense_decode_lse(q, k, *, scale=None, softcap=None):
    """Float64 log-sum-exp for a one-token decode query."""
    q = q.astype(np.float64)
    k = k.astype(np.float64)
    batch, heads_q, _, dim = q.shape
    heads_k = k.shape[1]
    group = heads_q // heads_k
    factor = 1.0 / np.sqrt(dim) if scale is None else float(scale)
    lse = np.zeros((batch, heads_q), dtype=np.float64)
    for row in range(batch):
        k_row = np.repeat(k[row], group, axis=0)
        # q[row] is [heads_q, 1, dim] and k_row transposed is
        # [heads_q, dim, seq_k].
        scores = np.matmul(q[row], np.swapaxes(k_row, 1, 2)) * factor
        if softcap is not None and softcap > 0.0:
            scores = softcap * np.tanh(scores / softcap)
        top = scores.max(axis=-1, keepdims=True)
        lse[row] = top[:, 0, 0] + np.log(
            np.exp(scores - top).sum(axis=-1)
        )[:, 0]
    return lse


def _dense_query_lse(q, k, *, scale=None, softcap=None, causal=False):
    """Float64 log-sum-exp for a batched query ``[B, Hq, Tq, D]``."""
    q = q.astype(np.float64)
    k = k.astype(np.float64)
    batch, heads_q, seq_q, dim = q.shape
    seq_k = k.shape[2]
    group = heads_q // k.shape[1]
    factor = 1.0 / np.sqrt(dim) if scale is None else float(scale)
    lse = np.zeros((batch, heads_q, seq_q), dtype=np.float64)
    for row in range(batch):
        k_row = np.repeat(k[row], group, axis=0)
        scores = np.matmul(q[row], np.swapaxes(k_row, 1, 2)) * factor
        if softcap is not None and softcap > 0.0:
            scores = softcap * np.tanh(scores / softcap)
        if causal:
            q_rows = np.arange(seq_q, dtype=np.float64)[:, None]
            k_cols = np.arange(seq_k, dtype=np.float64)[None, :]
            scores = np.where(
                k_cols <= q_rows + float(seq_k - seq_q), scores, -np.inf
            )
        top = scores.max(axis=-1, keepdims=True)
        lse[row] = top[..., 0] + np.log(np.exp(scores - top).sum(axis=-1))
    return lse


def _max_error(got, want):
    got = got.astype(np.float64)
    want = want.astype(np.float64)
    return float(np.abs(got - want).max() / max(1.0, np.abs(want).max()))


def _make_cache(
    *,
    block_size=128,
    num_pages=16,
    batch_size=2,
    num_kv_heads=2,
    head_dim=64,
    dtype=tp.float16,
    num_layers=1,
):
    return VMMPagedCache(
        block_size=block_size,
        num_pages=num_pages,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        num_layers=num_layers,
        device="cuda:0",
    )


@CUDA
def test_update_and_gather_match_contiguous_cache_protocol():
    cache = _make_cache(
        num_pages=16, batch_size=2, num_kv_heads=2, head_dim=32, dtype=tp.float16,
        num_layers=2,
    )
    tp.manual_seed(123)
    k1 = tp.randn(2, 2, 3, 32, dtype=tp.float16, device="cuda:0") * 0.3
    v1 = tp.randn(2, 2, 3, 32, dtype=tp.float16, device="cuda:0") * 0.3
    k2 = tp.randn(2, 2, 5, 32, dtype=tp.float16, device="cuda:0") * 0.3
    v2 = tp.randn(2, 2, 5, 32, dtype=tp.float16, device="cuda:0") * 0.3

    cache.append(k1, v1, layer_idx=0)
    gathered_k, gathered_v = cache.gather(0)
    assert tuple(gathered_k.shape) == (2, 2, 3, 32)
    assert tuple(gathered_v.shape) == (2, 2, 3, 32)
    assert tp.allclose(gathered_k, k1, atol=0, rtol=0)
    assert tp.allclose(gathered_v, v1, atol=0, rtol=0)

    got_k, got_v = cache.update(k2, v2, layer_idx=0)
    ref_k = tp.cat([k1, k2], dim=2)
    ref_v = tp.cat([v1, v2], dim=2)
    assert tuple(got_k.shape) == (2, 2, 8, 32)
    assert tp.allclose(got_k, ref_k, atol=0, rtol=0)
    assert tp.allclose(got_v, ref_v, atol=0, rtol=0)
    assert cache.get_seq_length(0) == 8
    assert cache.row_seq_lengths(0) == (8, 8)
    assert cache.seqused_k(0).cpu().tolist() == [8, 8]
    table = cache.block_table(0)
    assert table.dtype == tp.int32
    assert int(table[:, 0].min().item()) >= 0
    assert tuple(cache.key_pool(0).shape) == (16, 128, 2, 32)
    assert cache.key_pool(0).dtype == tp.float16
    assert cache.value_pool(0).data_ptr() > cache.key_pool(0).data_ptr()

    # Layers are independent and lazily created; per-row lengths follow each
    # append.
    k_other = tp.randn(2, 2, 4, 32, dtype=tp.float16, device="cuda:0")
    v_other = tp.randn(2, 2, 4, 32, dtype=tp.float16, device="cuda:0")
    cache.append(k_other, v_other, layer_idx=1)
    assert cache.get_seq_length(0) == 8
    assert cache.get_seq_length(1) == 4
    assert len(cache) == 2
    assert tp.allclose(cache.gather(1)[0], k_other, atol=0, rtol=0)

    with pytest.raises(ValueError):
        cache.append(tp.randn(2, 1, 1, 32, dtype=tp.float16, device="cuda:0"),
                     tp.randn(2, 1, 1, 32, dtype=tp.float16, device="cuda:0"))
    with pytest.raises(TypeError):
        cache.append(tp.randn(2, 2, 1, 32, device="cuda:0"),
                     tp.randn(2, 2, 1, 32, device="cuda:0"))
    with pytest.raises(ValueError):
        cache.append(tp.randn(1, 2, 1, 32, dtype=tp.float16, device="cuda:0"),
                     tp.randn(1, 2, 1, 32, dtype=tp.float16, device="cuda:0"))
    with pytest.raises(IndexError):
        cache.append(k1, v1, layer_idx=2)

    ptr = cache.key_pool(0).data_ptr()
    cache.reset()
    assert len(cache) == 0
    assert cache.get_seq_length(0) == 0
    assert cache.mapped_bytes == 0
    # Region reuse keeps the virtual address stable after reset.
    cache.append(k1, v1, layer_idx=0)
    assert cache.key_pool(0).data_ptr() == ptr
    assert tp.allclose(cache.gather(0)[0], k1, atol=0, rtol=0)


@CUDA
def test_sparse_residency_maps_allocated_chunks_and_releases_on_drop():
    cache = _make_cache(
        block_size=128, num_pages=12, batch_size=1, num_kv_heads=8, head_dim=128,
        dtype=tp.float16,
    )
    chunk = cache.chunk_size
    page_bytes = 128 * 8 * 128 * 2
    assert cache.page_bytes == page_bytes
    assert tuple(cache.key_pool(0).shape) == (12, 128, 8, 128)
    assert cache.mapped_bytes == 0
    assert cache.allocated_pages(0) == 0

    def rand_kv(seq):
        k = tp.randn(1, 8, seq, 128, dtype=tp.float16, device="cuda:0") * 0.2
        v = tp.randn(1, 8, seq, 128, dtype=tp.float16, device="cuda:0") * 0.2
        return k, v

    # One page touches two chunks: its K half and its V half.
    cache.append(*rand_kv(128))
    assert cache.allocated_pages(0) == 1
    assert cache.mapped_chunks(0) == 2
    assert cache.mapped_bytes == 2 * chunk

    # Up to eight pages fit in the already-mapped pair of chunks.
    cache.append(*rand_kv(7 * 128))
    assert cache.allocated_pages(0) == 8
    assert cache.mapped_chunks(0) == 2
    assert cache.mapped_bytes == 2 * chunk

    # The ninth page crosses into the second K/V chunk pair.
    cache.append(*rand_kv(1))
    assert cache.allocated_pages(0) == 9
    assert cache.mapped_chunks(0) == 4
    assert cache.mapped_bytes == 4 * chunk
    assert cache.total_chunks(0) == 4
    assert tuple(cache.key_pool(0).shape) == (12, 128, 8, 128)

    gathered_k, _ = cache.gather(0)
    assert tuple(gathered_k.shape) == (1, 8, 8 * 128 + 1, 128)

    cache.drop_rows(0)
    assert cache.allocated_pages(0) == 0
    assert cache.mapped_chunks(0) == 0
    assert cache.mapped_bytes == 0
    assert cache.row_seq_lengths(0) == (0,)
    assert cache.seqused_k(0).cpu().tolist() == [0]

    # Freed chunks page back in cleanly for the next sequence.
    k, v = rand_kv(1)
    cache.append(k, v)
    assert cache.allocated_pages(0) == 1
    assert cache.mapped_chunks(0) == 2
    assert tp.allclose(cache.gather_row(0)[0], k[0], atol=0, rtol=0)

    with pytest.raises(IndexError):
        cache.drop_rows(1)


@CUDA
def test_ragged_rows_share_chunks_and_decode_with_seqused_lengths():
    cache = _make_cache(
        block_size=128, num_pages=8, batch_size=2, num_kv_heads=2, head_dim=32,
        dtype=tp.float16,
    )
    tp.manual_seed(19)
    k_full = tp.randn(2, 2, 128, 32, dtype=tp.float16, device="cuda:0") * 0.2
    v_full = tp.randn(2, 2, 128, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(k_full, v_full)
    cache.drop_rows(0)
    assert cache.row_seq_lengths(0) == (0, 128)

    k_step = tp.randn(2, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    v_step = tp.randn(2, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(k_step, v_step)
    assert cache.row_seq_lengths(0) == (1, 129)
    assert cache.allocated_pages(0) == 3
    # All eight small pages share the same pair of VMM chunks, so releasing
    # one row's pages leaves the shared chunks resident for the other row.
    assert cache.mapped_chunks(0) == 2

    gathered_k, _ = cache.gather(0)
    assert tuple(gathered_k.shape) == (2, 2, 129, 32)
    assert tp.allclose(gathered_k[0, :, 0], k_step[0, :, 0], atol=0, rtol=0)
    assert tp.allclose(
        gathered_k[0, :, 1:],
        tp.zeros(2, 128, 32, dtype=tp.float16, device="cuda:0"),
        atol=0, rtol=0,
    )
    assert tp.allclose(gathered_k[1, :, :128], k_full[1], atol=0, rtol=0)
    assert tp.allclose(gathered_k[1, :, 128], k_step[1, :, 0], atol=0, rtol=0)

    q = tp.randn(2, 4, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    out = cache.attention(q, scale=0.2, window_size=(-1, 0))
    row0 = _dense_reference(
        q[0:1].float().cpu().numpy(),
        k_step[0:1].float().cpu().numpy(),
        v_step[0:1].float().cpu().numpy(),
        scale=0.2,
        causal=True,
    )
    row1 = _dense_reference(
        q[1:2].float().cpu().numpy(),
        tp.cat([k_full[1:2], k_step[1:2]], dim=2).float().cpu().numpy(),
        tp.cat([v_full[1:2], v_step[1:2]], dim=2).float().cpu().numpy(),
        scale=0.2,
        causal=True,
    )
    got = out.float().cpu().numpy()
    assert _max_error(got[0:1], row0) < 4e-2
    assert _max_error(got[1:2], row1) < 4e-2

    cache.drop_rows(1)
    assert cache.row_seq_lengths(0) == (1, 0)
    assert cache.mapped_chunks(0) == 2
    cache.drop_rows(0)
    assert cache.mapped_chunks(0) == 0


@CUDA
def test_fork_row_shares_aligned_prefix_across_layers_without_copy():
    cache = _make_cache(
        block_size=128, num_pages=16, batch_size=3, num_kv_heads=2, head_dim=64,
        dtype=tp.float16, num_layers=2,
    )
    tp.manual_seed(23)
    prompt_k = [
        tp.randn(2, 256, 64, dtype=tp.float16, device="cuda:0") * 0.2
        for _ in range(2)
    ]
    prompt_v = [
        tp.randn(2, 256, 64, dtype=tp.float16, device="cuda:0") * 0.2
        for _ in range(2)
    ]
    for layer in range(2):
        cache.append_row(prompt_k[layer], prompt_v[layer], 0, layer_idx=layer)
        assert cache.row_seq_lengths(layer) == (256, 0, 0)
    assert cache.allocated_pages(0) == 2
    assert cache.allocated_pages(1) == 2

    cache.fork_row(target_row=1, source_row=0)
    cache.fork_row(target_row=2, source_row=0)
    for layer in range(2):
        assert cache.row_seq_lengths(layer) == (256, 256, 256)
        assert cache.allocated_pages(layer) == 2
        for row in (1, 2):
            got_k, got_v = cache.gather_row(row, layer_idx=layer)
            assert tp.allclose(got_k, prompt_k[layer], atol=0, rtol=0)
            assert tp.allclose(got_v, prompt_v[layer], atol=0, rtol=0)
        table = cache.block_table(layer).cpu().tolist()
        assert table[0][:2] == table[1][:2] == table[2][:2]

    # A shared full prefix page is never copied: each decode row only maps its
    # own suffix page.
    words = [
        tp.randn(3, 2, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
        for _ in range(4)
    ]
    cache.append(words[0], words[1], layer_idx=0)
    cache.append(words[2], words[3], layer_idx=1)
    assert cache.row_seq_lengths(0) == (257, 257, 257)
    assert cache.allocated_pages(0) == 5
    table = cache.block_table(0).cpu().tolist()
    assert table[0][:2] == table[1][:2] == table[2][:2]
    assert len({table[0][2], table[1][2], table[2][2]}) == 3
    for row in range(3):
        got_k, got_v = cache.gather_row(row)
        assert tp.allclose(
            got_k[:, :256], prompt_k[0], atol=0, rtol=0,
        )
        assert tp.allclose(got_v[:, :256], prompt_v[0], atol=0, rtol=0)
        assert tp.allclose(got_k[:, 256], words[0][row, :, 0], atol=0, rtol=0)
        assert tp.allclose(got_v[:, 256], words[1][row, :, 0], atol=0, rtol=0)

    q = tp.randn(3, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
    out = cache.attention(q, scale=0.125, window_size=(-1, 0))
    assert tuple(out.shape) == (3, 4, 1, 64)
    for row in range(3):
        row_k = tp.cat([prompt_k[0], words[0][row]], dim=1)
        row_v = tp.cat([prompt_v[0], words[1][row]], dim=1)
        want = _dense_reference(
            q[row : row + 1].float().cpu().numpy(),
            row_k.reshape(1, 2, 257, 64).float().cpu().numpy(),
            row_v.reshape(1, 2, 257, 64).float().cpu().numpy(),
            scale=0.125,
            causal=True,
        )
        assert _max_error(out[row : row + 1].float().cpu().numpy(), want) < 4e-2

    # Suspending snapshots each physical page once and restores shared page
    # references intact.
    mapped_before = cache.mapped_bytes
    cache.suspend()
    assert cache.mapped_bytes == 0
    cache.resume()
    assert cache.mapped_bytes == mapped_before
    for row in range(3):
        got_k, _ = cache.gather_row(row)
        assert tp.allclose(got_k[:, :256], prompt_k[0], atol=0, rtol=0)

    # Dropping one branch frees only its private suffix page; the shared
    # prompt pages stay resident until the last referencing branch goes.
    cache.drop_rows([0, 1])
    assert cache.row_seq_lengths(0) == (0, 0, 257)
    assert cache.allocated_pages(0) == 3
    assert cache.mapped_chunks(0) == 2
    cache.drop_rows(2)
    assert cache.allocated_pages(0) == 0
    assert cache.mapped_chunks(0) == 0


@CUDA
def test_share_prefix_copies_on_write_only_for_shared_partial_pages():
    cache = _make_cache(
        block_size=128, num_pages=8, batch_size=2, num_kv_heads=2, head_dim=32,
        dtype=tp.float16,
    )
    tp.manual_seed(29)
    prompt_k = tp.randn(2, 200, 32, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(2, 200, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k, prompt_v, 0)
    assert cache.row_seq_lengths(0) == (200, 0)
    assert cache.allocated_pages(0) == 2

    cache.share_prefix(target_row=1, source_row=0, length=200)
    assert cache.row_seq_lengths(0) == (200, 200)
    assert cache.allocated_pages(0) == 2
    assert tp.allclose(cache.gather_row(1)[0], prompt_k, atol=0, rtol=0)

    with pytest.raises(RuntimeError):
        cache.share_prefix(target_row=1, source_row=0)
    with pytest.raises(ValueError):
        cache.share_prefix(target_row=0, source_row=0)
    with pytest.raises(RuntimeError):
        cache.fork_row(target_row=1, source_row=0)
    cache.drop_rows(1)
    with pytest.raises(ValueError):
        cache.share_prefix(target_row=1, source_row=0, length=201)
    with pytest.raises(ValueError):
        cache.share_prefix(target_row=1, source_row=0, length=0)
    cache.share_prefix(target_row=1, source_row=0, length=200)

    next_k = tp.randn(1, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    next_v = tp.randn(1, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(next_k, next_v, 1)
    assert cache.row_seq_lengths(0) == (200, 201)
    assert cache.allocated_pages(0) == 3
    source_k, _ = cache.gather_row(0)
    target_k, _ = cache.gather_row(1)
    assert tp.allclose(source_k, prompt_k, atol=0, rtol=0)
    assert tp.allclose(target_k[:, :200], prompt_k, atol=0, rtol=0)
    assert tp.allclose(target_k[:, 200], next_k[0, :, 0], atol=0, rtol=0)

    # The source row still owns the original partial page, so writing it next
    # needs no copy, and the target's copied page is not disturbed.
    src_next_k = tp.randn(2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    src_next_v = tp.randn(2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(src_next_k, src_next_v, 0)
    assert cache.allocated_pages(0) == 3
    assert cache.row_seq_lengths(0) == (201, 201)
    source_k, _ = cache.gather_row(0)
    target_k, _ = cache.gather_row(1)
    assert tp.allclose(source_k[:, :200], prompt_k, atol=0, rtol=0)
    assert tp.allclose(source_k[:, 200], src_next_k[:, 0], atol=0, rtol=0)
    assert tp.allclose(target_k[:, :200], prompt_k, atol=0, rtol=0)
    assert tp.allclose(target_k[:, 200], next_k[0, :, 0], atol=0, rtol=0)

    # A shorter partial prefix shares pages and still copies on write; the
    # source row's token at the overwritten position stays intact.
    cache.drop_rows(1)
    cache.share_prefix(target_row=1, source_row=0, length=130)
    assert cache.row_seq_lengths(0) == (201, 130)
    last_k = tp.randn(2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    last_v = tp.randn(2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(last_k, last_v, 1)
    src_k, _ = cache.gather_row(0)
    tgt_k, _ = cache.gather_row(1)
    assert tp.allclose(tgt_k[:, :130], src_k[:, :130], atol=0, rtol=0)
    assert tp.allclose(tgt_k[:, 130], last_k[:, 0], atol=0, rtol=0)
    assert tp.allclose(src_k[:, 130], prompt_k[:, 130], atol=0, rtol=0)


@CUDA
def test_copy_on_write_for_multiple_shared_partial_branches():
    cache = _make_cache(
        block_size=128, num_pages=8, batch_size=2, num_kv_heads=2, head_dim=32,
        dtype=tp.float16,
    )
    tp.manual_seed(31)
    prompt_k = tp.randn(2, 130, 32, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(2, 130, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k, prompt_v, 0)
    cache.share_prefix(target_row=1, source_row=0)
    assert cache.allocated_pages(0) == 2

    next_k = tp.randn(2, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    next_v = tp.randn(2, 2, 1, 32, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(next_k, next_v)
    assert cache.row_seq_lengths(0) == (131, 131)
    # Both branches copy the shared partial page; the full shared prefix page
    # remains shared, and the replaced page returns to the free list.
    assert cache.allocated_pages(0) == 3
    for row in range(2):
        got_k, _ = cache.gather_row(row)
        assert tp.allclose(got_k[:, :130], prompt_k, atol=0, rtol=0)
        assert tp.allclose(got_k[:, 130], next_k[row, :, 0], atol=0, rtol=0)
    cache.drop_rows(1)
    assert cache.allocated_pages(0) == 2
    cache.drop_rows(0)
    assert cache.allocated_pages(0) == 0
    assert cache.mapped_chunks(0) == 0


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_shared_prefix_decode_splits_long_prefix_and_merges_suffix(dtype):
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=dtype,
    )
    tp.manual_seed(79)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    assert cache.allocated_pages(0) == 8
    q = tp.randn(4, 4, 1, 64, dtype=dtype, device="cuda:0") * 0.3
    scale = 0.125
    tol = 4e-2 if dtype == tp.float16 else 9e-2
    lse_tol = 2e-2 if dtype == tp.float16 else 4e-2

    prefix_k = np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0)
    prefix_v = np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0)
    want = _dense_reference(
        q.float().cpu().numpy(), prefix_k, prefix_v, scale=scale, causal=True,
    )
    out, lse = cache.attention(
        q, scale=scale, window_size=(-1, 0), return_lse=True,
    )
    assert tuple(out.shape) == (4, 4, 1, 64)
    assert tuple(lse.shape) == (4, 4)
    assert _max_error(out.float().cpu().numpy(), want) < tol
    want_lse = _dense_decode_lse(q.float().cpu().numpy(), prefix_k, scale=scale)
    assert (
        np.abs(lse.float().cpu().numpy().T - want_lse).max()
        / max(1.0, np.abs(want_lse).max())
        < lse_tol
    )

    # Appending private suffix tokens invalidates the split plan; the shared
    # prefix stays split across chunks and the suffix is merged via LSE.
    suffix_len = 130
    suffix_k = tp.randn(4, 2, suffix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    suffix_v = tp.randn(4, 2, suffix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    cache.append(suffix_k, suffix_v)
    assert cache.row_seq_lengths(0) == (1154, 1154, 1154, 1154)
    assert cache.allocated_pages(0) == 16
    full_k = np.concatenate(
        [prefix_k, suffix_k.float().cpu().numpy()], axis=2
    )
    full_v = np.concatenate(
        [prefix_v, suffix_v.float().cpu().numpy()], axis=2
    )
    want_full = _dense_reference(
        q.float().cpu().numpy(), full_k, full_v, scale=scale, causal=True,
    )
    out_full, lse_full = cache.attention(
        q, scale=scale, window_size=(-1, 0), return_lse=True,
    )
    assert _max_error(out_full.float().cpu().numpy(), want_full) < tol
    want_lse_full = _dense_decode_lse(
        q.float().cpu().numpy(), full_k, scale=scale,
    )
    assert (
        np.abs(lse_full.float().cpu().numpy().T - want_lse_full).max()
        / max(1.0, np.abs(want_lse_full).max())
        < lse_tol
    )


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [True, False])
def test_shared_prefix_speculative_query_folds_tokens_with_lse(dtype, causal):
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=dtype,
    )
    tp.manual_seed(83)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=dtype, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    suffix_k = tp.randn(4, 2, 130, 64, dtype=dtype, device="cuda:0") * 0.2
    suffix_v = tp.randn(4, 2, 130, 64, dtype=dtype, device="cuda:0") * 0.2
    cache.append(suffix_k, suffix_v)
    seq_q = 3
    q = tp.randn(4, 4, seq_q, 64, dtype=dtype, device="cuda:0") * 0.3
    window = (-1, 0) if causal else (-1, -1)
    scale = 0.125
    tol = 4e-2 if dtype == tp.float16 else 9e-2
    lse_tol = 2e-2 if dtype == tp.float16 else 4e-2

    full_k = np.concatenate(
        [
            np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0),
            suffix_k.float().cpu().numpy(),
        ],
        axis=2,
    )
    full_v = np.concatenate(
        [
            np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0),
            suffix_v.float().cpu().numpy(),
        ],
        axis=2,
    )
    want = _dense_reference(
        q.float().cpu().numpy(), full_k, full_v,
        scale=scale, causal=causal,
    )
    out, lse = cache.attention(
        q, scale=scale, window_size=window, return_lse=True,
    )
    assert tuple(out.shape) == (4, 4, seq_q, 64)
    assert tuple(lse.shape) == (4, 4 * seq_q)
    assert _max_error(out.float().cpu().numpy(), want) < tol
    want_lse = _dense_query_lse(
        q.float().cpu().numpy(), full_k, scale=scale, causal=causal,
    )
    got_lse = (
        lse.float().cpu().numpy().reshape(4, 4, seq_q).transpose(1, 0, 2)
    )
    assert (
        np.abs(got_lse - want_lse).max()
        / max(1.0, np.abs(want_lse).max())
        < lse_tol
    )


@CUDA
def test_incremental_single_token_append_updates_shared_prefix_plan():
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(97)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    suffix_k = tp.randn(4, 2, 127, 64, dtype=tp.float16, device="cuda:0") * 0.2
    suffix_v = tp.randn(4, 2, 127, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(suffix_k, suffix_v)
    assert cache.row_seq_lengths(0) == (1151, 1151, 1151, 1151)
    assert cache.allocated_pages(0) == 12
    prefix_k = np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0)
    prefix_v = np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0)
    suffix_k_np = suffix_k.float().cpu().numpy()
    suffix_v_np = suffix_v.float().cpu().numpy()
    q = tp.randn(4, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    scale = 0.125
    for step in range(4):
        next_k = tp.randn(4, 2, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
        next_v = tp.randn(4, 2, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append(next_k, next_v)
        suffix_k_np = np.concatenate(
            [suffix_k_np, next_k.float().cpu().numpy()], axis=2
        )
        suffix_v_np = np.concatenate(
            [suffix_v_np, next_v.float().cpu().numpy()], axis=2
        )
        if step == 1:
            # The previous step filled the last slot of the private suffix
            # page; this append allocates the next page for every row.
            assert cache.allocated_pages(0) == 16
        want = _dense_reference(
            q.float().cpu().numpy(),
            np.concatenate([prefix_k, suffix_k_np], axis=2),
            np.concatenate([prefix_v, suffix_v_np], axis=2),
            scale=scale,
            causal=True,
        )
        out = cache.attention(q, scale=scale, window_size=(-1, 0))
        assert _max_error(out.float().cpu().numpy(), want) < 4e-2


@CUDA
@pytest.mark.parametrize("causal", [True, False])
def test_incremental_append_updates_speculative_shared_prefix_plan(causal):
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(101)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    suffix_k = tp.randn(4, 2, 128, 64, dtype=tp.float16, device="cuda:0") * 0.2
    suffix_v = tp.randn(4, 2, 128, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(suffix_k, suffix_v)
    prefix_k = np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0)
    prefix_v = np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0)
    all_k = np.concatenate([prefix_k, suffix_k.float().cpu().numpy()], axis=2)
    all_v = np.concatenate([prefix_v, suffix_v.float().cpu().numpy()], axis=2)
    seq_q = 3
    q = tp.randn(4, 4, seq_q, 64, dtype=tp.float16, device="cuda:0") * 0.3
    window = (-1, 0) if causal else (-1, -1)
    scale = 0.125
    for _ in range(3):
        next_k = tp.randn(4, 2, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
        next_v = tp.randn(4, 2, 1, 64, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append(next_k, next_v)
        all_k = np.concatenate([all_k, next_k.float().cpu().numpy()], axis=2)
        all_v = np.concatenate([all_v, next_v.float().cpu().numpy()], axis=2)
        want = _dense_reference(
            q.float().cpu().numpy(), all_k, all_v, scale=scale, causal=causal
        )
        out = cache.attention(q, scale=scale, window_size=window)
        assert _max_error(out.float().cpu().numpy(), want) < 4e-2
    assert cache.row_seq_lengths(0) == (1155, 1155, 1155, 1155)


@CUDA
@pytest.mark.parametrize("causal", [True, False])
def test_incremental_multi_token_append_updates_speculative_plan(causal):
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(113)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    suffix_k = tp.randn(4, 2, 128, 64, dtype=tp.float16, device="cuda:0") * 0.2
    suffix_v = tp.randn(4, 2, 128, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(suffix_k, suffix_v)
    prefix_k = np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0)
    prefix_v = np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0)
    all_k = np.concatenate([prefix_k, suffix_k.float().cpu().numpy()], axis=2)
    all_v = np.concatenate([prefix_v, suffix_v.float().cpu().numpy()], axis=2)
    seq_q = 4
    q = tp.randn(4, 4, seq_q, 64, dtype=tp.float16, device="cuda:0") * 0.3
    window = (-1, 0) if causal else (-1, -1)
    scale = 0.125
    for step in range(3):
        next_k = tp.randn(4, 2, seq_q, 64, dtype=tp.float16, device="cuda:0") * 0.2
        next_v = tp.randn(4, 2, seq_q, 64, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append(next_k, next_v)
        all_k = np.concatenate([all_k, next_k.float().cpu().numpy()], axis=2)
        all_v = np.concatenate([all_v, next_v.float().cpu().numpy()], axis=2)
        if step == 0:
            # First multi-token append allocates a fresh private page for each
            # row and invalidates the old plan before rebuilding it.
            assert cache.allocated_pages(0) == 16
        want = _dense_reference(
            q.float().cpu().numpy(), all_k, all_v, scale=scale, causal=causal
        )
        out = cache.attention(q, scale=scale, window_size=window)
        assert _max_error(out.float().cpu().numpy(), want) < 4e-2
    assert cache.row_seq_lengths(0) == (1164, 1164, 1164, 1164)


@CUDA
def test_capacity_limits_and_explicit_reserve_validation():
    with pytest.raises(ValueError):
        VMMPagedCache(
            block_size=128,
            num_pages=4,
            batch_size=1,
            num_kv_heads=1,
            head_dim=16,
            reserve_bytes=1024,
            device="cuda:0",
        )

    narrow = VMMPagedCache(
        block_size=128,
        num_pages=4,
        batch_size=1,
        num_kv_heads=1,
        head_dim=16,
        dtype=tp.float16,
        max_blocks_per_row=1,
        device="cuda:0",
    )
    k = tp.randn(1, 1, 128, 16, dtype=tp.float16, device="cuda:0")
    v = tp.randn(1, 1, 128, 16, dtype=tp.float16, device="cuda:0")
    narrow.append(k, v)
    with pytest.raises(RuntimeError):
        narrow.append(k[:, :, :1], v[:, :, :1])

    one_page = VMMPagedCache(
        block_size=128,
        num_pages=1,
        batch_size=1,
        num_kv_heads=1,
        head_dim=16,
        dtype=tp.float16,
        device="cuda:0",
    )
    one_page.append(k, v)
    with pytest.raises(RuntimeError):
        one_page.append(k[:, :, :1], v[:, :, :1])


@CUDA
def test_suspend_resume_preserves_pointers_data_and_releases_memory():
    cache = _make_cache(
        block_size=128, num_pages=32, batch_size=2, num_kv_heads=4, head_dim=128,
        dtype=tp.float16, num_layers=2,
    )
    tp.manual_seed(7)
    seq = 10 * 128
    for layer in range(2):
        k = tp.randn(2, 4, seq, 128, dtype=tp.float16, device="cuda:0") * 0.2
        v = tp.randn(2, 4, seq, 128, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append(k, v, layer_idx=layer)
    before_k, before_v = cache.gather(0)
    before_k = before_k.clone()
    before_v = before_v.clone()
    before_layer1 = cache.gather(1)[0].clone()
    k_ptr = cache.key_pool(0).data_ptr()
    v_ptr = cache.value_pool(0).data_ptr()
    mapped_before = cache.mapped_bytes
    assert mapped_before > 0
    assert cache.allocated_pages(0) == 20
    assert cache.mapped_chunks(0) > 0

    tp.cuda.synchronize()
    free_before, _ = tp.cuda.mem_get_info()
    cache.suspend()
    tp.cuda.synchronize()
    free_after, _ = tp.cuda.mem_get_info()
    assert cache.is_suspended
    assert cache.mapped_bytes == 0
    assert cache.mapped_chunks(0) == 0
    assert cache.mapped_chunks(1) == 0
    # Physical backing is returned to the driver, not just hidden from stats.
    assert free_after - free_before >= max(mapped_before // 4, 1 << 20)

    with pytest.raises(RuntimeError):
        cache.append(
            tp.randn(2, 4, 1, 128, dtype=tp.float16, device="cuda:0"),
            tp.randn(2, 4, 1, 128, dtype=tp.float16, device="cuda:0"),
        )
    with pytest.raises(RuntimeError):
        cache.gather(0)
    with pytest.raises(RuntimeError):
        cache.drop_rows(0)
    with pytest.raises(RuntimeError):
        cache.attention(
            tp.randn(2, 4, 1, 128, dtype=tp.float16, device="cuda:0")
        )

    cache.resume()
    assert not cache.is_suspended
    assert cache.mapped_bytes == mapped_before
    assert cache.key_pool(0).data_ptr() == k_ptr
    assert cache.value_pool(0).data_ptr() == v_ptr
    assert tp.allclose(cache.gather(0)[0], before_k, atol=0, rtol=0)
    assert tp.allclose(cache.gather(0)[1], before_v, atol=0, rtol=0)
    assert tp.allclose(cache.gather(1)[0], before_layer1, atol=0, rtol=0)

    # The resumed cache accepts new tokens and keeps the old prefix.
    k_new = tp.randn(2, 4, 1, 128, dtype=tp.float16, device="cuda:0") * 0.2
    v_new = tp.randn(2, 4, 1, 128, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(k_new, v_new)
    after_k, _ = cache.gather(0)
    assert tuple(after_k.shape) == (2, 4, seq + 1, 128)
    assert tp.allclose(after_k[:, :, :seq], before_k, atol=0, rtol=0)
    assert tp.allclose(after_k[:, :, seq:], k_new, atol=0, rtol=0)

    # A second suspend/resume round trip is equally stable.
    cache.suspend()
    assert cache.mapped_bytes == 0
    cache.resume()
    assert cache.mapped_bytes == mapped_before
    assert cache.key_pool(0).data_ptr() == k_ptr


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softcap", [None, 2.0])
def test_paged_attention_matches_dense_reference(dtype, causal, softcap):
    cache = _make_cache(
        block_size=128, num_pages=16, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=dtype,
    )
    tp.manual_seed(41)
    batch, heads_q, heads_k, dim = 2, 4, 2, 64
    seq_k, seq_q = 131, 131
    scale = 0.125
    window = (-1, 0) if causal else (-1, -1)

    k = tp.randn(batch, heads_k, seq_k, dim, dtype=dtype, device="cuda:0") * 0.3
    v = tp.randn(batch, heads_k, seq_k, dim, dtype=dtype, device="cuda:0") * 0.3
    q = tp.randn(batch, heads_q, seq_q, dim, dtype=dtype, device="cuda:0") * 0.3
    cache.append(k, v)
    # 131 tokens cross a 128-token page boundary.
    assert cache.allocated_pages(0) == 4
    out = cache.attention(
        q, scale=scale, window_size=window, softcap=softcap,
    )
    assert tuple(out.shape) == (batch, heads_q, seq_q, dim)
    assert out.dtype == dtype
    got = out.float().cpu().numpy()
    want = _dense_reference(
        q.float().cpu().numpy(),
        k.float().cpu().numpy(),
        v.float().cpu().numpy(),
        scale=scale,
        causal=causal,
        softcap=softcap,
    )
    tol = 4e-2 if dtype == tp.float16 else 9e-2
    assert _max_error(got, want) < tol

    # The same query in packed layout follows the same path.
    packed_q = q.transpose(1, 2).contiguous().reshape(batch * seq_q, heads_q, dim)
    cu_q = tp.arange(batch + 1, dtype=tp.int32, device="cuda:0") * seq_q
    out_packed = cache.attention(
        packed_q,
        cu_seq_q=cu_q,
        max_q=seq_q,
        scale=scale,
        window_size=window,
        softcap=softcap,
    )
    assert tuple(out_packed.shape) == (batch * seq_q, heads_q, dim)
    packed_np = (
        out_packed.reshape(batch, seq_q, heads_q, dim).transpose(1, 2)
        .float().cpu().numpy()
    )
    assert _max_error(packed_np, got) < 2e-2

    # One-token decode sees the whole cached prefix for the bottom-right
    # causal diagonal, and adds a new page once the boundary is crossed again.
    k_next = tp.randn(batch, heads_k, 1, dim, dtype=dtype, device="cuda:0") * 0.3
    v_next = tp.randn(batch, heads_k, 1, dim, dtype=dtype, device="cuda:0") * 0.3
    cache.append(k_next, v_next)
    assert cache.allocated_pages(0) == 4
    all_k = tp.cat([k, k_next], dim=2)
    all_v = tp.cat([v, v_next], dim=2)
    q_decode = tp.randn(batch, heads_q, 1, dim, dtype=dtype, device="cuda:0") * 0.3
    out_decode, lse = cache.attention(
        q_decode,
        scale=scale,
        window_size=window,
        softcap=softcap,
        return_lse=True,
    )
    assert tuple(out_decode.shape) == (batch, heads_q, 1, dim)
    assert tuple(lse.shape) == (heads_q, batch)
    want_decode = _dense_reference(
        q_decode.float().cpu().numpy(),
        all_k.float().cpu().numpy(),
        all_v.float().cpu().numpy(),
        scale=scale,
        causal=causal,
        softcap=softcap,
    )
    assert _max_error(out_decode.float().cpu().numpy(), want_decode) < tol

    # More decode tokens cross the second page boundary (258 tokens -> 3
    # pages per row) and attention reads the newly allocated pages.
    k_more = tp.randn(batch, heads_k, 126, dim, dtype=dtype, device="cuda:0") * 0.3
    v_more = tp.randn(batch, heads_k, 126, dim, dtype=dtype, device="cuda:0") * 0.3
    cache.append(k_more, v_more)
    assert cache.allocated_pages(0) == 6
    all_k = tp.cat([all_k, k_more], dim=2)
    all_v = tp.cat([all_v, v_more], dim=2)
    out_more = cache.attention(
        q_decode, scale=scale, window_size=window, softcap=softcap,
    )
    want_more = _dense_reference(
        q_decode.float().cpu().numpy(),
        all_k.float().cpu().numpy(),
        all_v.float().cpu().numpy(),
        scale=scale,
        causal=causal,
        softcap=softcap,
    )
    assert _max_error(out_more.float().cpu().numpy(), want_more) < tol


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.float32])
def test_small_block_size_falls_back_to_page_gather(dtype):
    cache = _make_cache(
        block_size=16, num_pages=8, batch_size=2, num_kv_heads=2, head_dim=32,
        dtype=dtype,
    )
    tp.manual_seed(53)
    k = tp.randn(2, 2, 41, 32, dtype=dtype, device="cuda:0") * 0.3
    v = tp.randn(2, 2, 41, 32, dtype=dtype, device="cuda:0") * 0.3
    q = tp.randn(2, 4, 41, 32, dtype=dtype, device="cuda:0") * 0.3
    cache.append(k, v)
    out = cache.attention(q, scale=0.2, window_size=(-1, 0))
    want = _dense_reference(
        q.float().cpu().numpy(),
        k.float().cpu().numpy(),
        v.float().cpu().numpy(),
        scale=0.2,
        causal=True,
    )
    tol = 5e-2 if dtype == tp.float16 else 2e-3
    assert _max_error(out.float().cpu().numpy(), want) < tol


@CUDA
def test_cuda_graph_replay_tracks_new_pages_and_suspend_resume():
    cache = _make_cache(
        block_size=128, num_pages=16, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(71)
    k = tp.randn(2, 2, 120, 64, dtype=tp.float16, device="cuda:0") * 0.3
    v = tp.randn(2, 2, 120, 64, dtype=tp.float16, device="cuda:0") * 0.3
    cache.append(k, v)
    q_static = tp.randn(2, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    want = cache.attention(
        q_static, scale=0.125, window_size=(-1, 0), max_k=256,
    )

    graph = tp.cuda.CUDAGraph()
    with tp.cuda.graph(graph):
        graph_out = cache.attention(
            q_static, scale=0.125, window_size=(-1, 0), max_k=256,
        )
    graph.replay()
    tp.cuda.synchronize()
    assert _max_error(
        graph_out.float().cpu().numpy(), want.float().cpu().numpy()
    ) < 1e-3

    # A fresh query replayed through the same graph reads new input values.
    q_next = tp.randn(2, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    q_static.copy_(q_next)
    graph.replay()
    tp.cuda.synchronize()
    want_next = cache.attention(q_next, scale=0.125, window_size=(-1, 0))
    assert _max_error(
        graph_out.float().cpu().numpy(), want_next.float().cpu().numpy()
    ) < 1e-3

    # Suspend releases the VMM chunks, resume restores the same addresses and
    # the previously captured graph keeps replaying correctly.
    pointers = (
        cache.key_pool(0).data_ptr(),
        cache.value_pool(0).data_ptr(),
        cache.block_table(0).data_ptr(),
        cache.seqused_k(0).data_ptr(),
    )
    cache.suspend()
    assert cache.mapped_bytes == 0
    cache.resume()
    assert cache.mapped_chunks(0) > 0
    assert pointers == (
        cache.key_pool(0).data_ptr(),
        cache.value_pool(0).data_ptr(),
        cache.block_table(0).data_ptr(),
        cache.seqused_k(0).data_ptr(),
    )
    q_after = tp.randn(2, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    q_static.copy_(q_after)
    graph.replay()
    tp.cuda.synchronize()
    want_after = cache.attention(q_after, scale=0.125, window_size=(-1, 0))
    assert _max_error(
        graph_out.float().cpu().numpy(), want_after.float().cpu().numpy()
    ) < 1e-3

    # Append past the first 128-token page: a new physical page and block-table
    # entry becomes live and the captured graph reads it through stable
    # pointers without being recaptured.
    k_more = tp.randn(2, 2, 10, 64, dtype=tp.float16, device="cuda:0") * 0.3
    v_more = tp.randn(2, 2, 10, 64, dtype=tp.float16, device="cuda:0") * 0.3
    cache.append(k_more, v_more)
    assert cache.row_seq_lengths(0) == (130, 130)
    assert cache.allocated_pages(0) == 4
    q_long = tp.randn(2, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    q_static.copy_(q_long)
    graph.replay()
    tp.cuda.synchronize()
    want_long = cache.attention(q_long, scale=0.125, window_size=(-1, 0))
    assert _max_error(
        graph_out.float().cpu().numpy(), want_long.float().cpu().numpy()
    ) < 2e-3


@CUDA
@pytest.mark.parametrize("seq_q", [1, 3])
@pytest.mark.parametrize("causal", [True, False])
def test_ragged_shared_prefix_fast_attention_matches_dense(seq_q, causal):
    cache = _make_cache(
        block_size=128, num_pages=96, batch_size=4, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(121)
    prefix_len = 1024
    prompt_k = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    prompt_v = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(prompt_k[0], prompt_v[0], 0)
    for row in range(1, 4):
        cache.fork_row(target_row=row, source_row=0)
    suffix_lens = [0, 5, 40, 131] if seq_q == 1 else [3, 5, 40, 131]
    sk_list = []
    sv_list = []
    for row, suffix_len in enumerate(suffix_lens):
        if suffix_len == 0:
            sk_list.append(None)
            sv_list.append(None)
            continue
        sk = tp.randn(2, suffix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
        sv = tp.randn(2, suffix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append_row(sk, sv, row)
        sk_list.append(sk)
        sv_list.append(sv)
    q = tp.randn(4, 4, seq_q, 64, dtype=tp.float16, device="cuda:0") * 0.3
    scale = 0.125
    window = (-1, 0) if causal else (-1, -1)
    out = cache.attention(q, scale=scale, window_size=window)
    assert tuple(out.shape) == (4, 4, seq_q, 64)
    prefix_k_np = np.repeat(prompt_k.float().cpu().numpy(), 4, axis=0)
    prefix_v_np = np.repeat(prompt_v.float().cpu().numpy(), 4, axis=0)
    out_np = out.float().cpu().numpy()
    q_np = q.float().cpu().numpy()
    for row in range(4):
        parts_k = [prefix_k_np[row]]
        parts_v = [prefix_v_np[row]]
        if sk_list[row] is not None:
            parts_k.append(sk_list[row].float().cpu().numpy())
            parts_v.append(sv_list[row].float().cpu().numpy())
        full_k = np.concatenate(parts_k, axis=1)[None]
        full_v = np.concatenate(parts_v, axis=1)[None]
        want = _dense_reference(
            q_np[row : row + 1], full_k, full_v, scale=scale, causal=causal
        )
        assert _max_error(out_np[row : row + 1], want) < 4e-2


@CUDA
def test_attention_row_matches_dense_prefix_prefill():
    cache = _make_cache(
        block_size=128, num_pages=64, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    tp.manual_seed(127)
    k = tp.randn(2, 2, 1152, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v = tp.randn(2, 2, 1152, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append(k, v)
    q = tp.randn(4, 37, 64, dtype=tp.float16, device="cuda:0") * 0.3
    out = cache.attention_row(1, q, scale=0.125, window_size=(-1, 0))
    assert tuple(out.shape) == (4, 37, 64)
    k_np = k.float().cpu().numpy()[1:2]
    v_np = v.float().cpu().numpy()[1:2]
    want = _dense_reference(
        q.float().cpu().numpy()[None], k_np, v_np, scale=0.125, causal=True
    )
    assert _max_error(out.float().cpu().numpy()[None], want) < 3e-2


@CUDA
def test_prefix_cache_adopts_registered_blocks_and_reports_hits():
    cache = _make_cache(
        block_size=128, num_pages=64, batch_size=3, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    manager = VMMPrefixCache(cache)
    tp.manual_seed(131)
    prefix_len = 1024
    system_tokens = list(range(prefix_len))
    k_prefix = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v_prefix = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    k_user = tp.randn(1, 2, 32, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v_user = tp.randn(1, 2, 32, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(k_prefix[0], v_prefix[0], 0)
    cache.append_row(k_user[0], v_user[0], 0)
    full_tokens = system_tokens + list(range(10000, 10032))
    assert manager.register_row_blocks(0, full_tokens) == 8
    manager.release_row(0)
    assert manager.cached_prefix_length(system_tokens) == prefix_len
    assert cache.page_refcount(0) == 1

    for row in (1, 2):
        matched = manager.adopt_prefix(row, system_tokens + list(range(row * 100, row * 100 + 32)))
        assert matched == prefix_len
        cache.append_row(k_user[0], v_user[0], row)
    assert cache.row_seq_lengths(0) == (0, prefix_len + 32, prefix_len + 32)
    assert cache.allocated_pages(0) == prefix_len // 128 + 2
    assert manager.stats()["prefix_hits"] == 2
    assert manager.stats()["prefix_tokens_matched"] == 2 * prefix_len
    # All rows sharing the prefix point at the same physical pages.
    assert cache.row_pages(1)[0] == cache.row_pages(2)[0]
    assert cache.page_refcount(0) == 3  # node + two active rows
    q = tp.randn(3, 4, 1, 64, dtype=tp.float16, device="cuda:0") * 0.3
    # Row 0 is empty; fill it by adopting the prefix and one private token so
    # all rows are active for the ragged decode comparison.
    matched0 = manager.adopt_prefix(0, system_tokens + list(range(200, 232)))
    assert matched0 == prefix_len
    k_row0 = tp.randn(1, 2, 32, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v_row0 = tp.randn(1, 2, 32, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(k_row0[0], v_row0[0], 0)
    out = cache.attention(q, scale=0.125, window_size=(-1, 0)).float().cpu().numpy()
    prefix_k_np = k_prefix.float().cpu().numpy()[0]
    prefix_v_np = v_prefix.float().cpu().numpy()[0]
    for row, (sk, sv) in enumerate(
        [(k_row0, v_row0), (k_user, v_user), (k_user, v_user)]
    ):
        k_np = np.concatenate([prefix_k_np, sk.float().cpu().numpy()[0]], axis=1)[None]
        v_np = np.concatenate([prefix_v_np, sv.float().cpu().numpy()[0]], axis=1)[None]
        want = _dense_reference(
            q.float().cpu().numpy()[row : row + 1], k_np, v_np, scale=0.125, causal=True
        )
        assert _max_error(out[row : row + 1], want) < 4e-2


@CUDA
def test_prefix_cache_evicts_unreferenced_lru_blocks_to_free_pages():
    cache = _make_cache(
        block_size=128, num_pages=10, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    manager = VMMPrefixCache(cache)
    tp.manual_seed(137)
    tokens_a = list(range(1024))
    k_a = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v_a = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(k_a[0], v_a[0], 0)
    manager.register_row_blocks(0, tokens_a)
    manager.release_row(0)
    assert manager.stats()["cached_blocks"] == 8
    assert cache.allocated_pages(0) == 8

    tokens_b = list(range(2000, 3024))
    k_b = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.3
    v_b = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.3
    cache.append_row(k_b[0], v_b[0], 0)
    assert manager.stats()["blocks_evicted"] == 6
    assert manager.stats()["cached_blocks"] == 2
    assert cache.allocated_pages(0) == 10
    assert manager.cached_prefix_length(tokens_a) == 256
    assert manager.cached_prefix_length(tokens_b) == 0
    gathered_k, gathered_v = cache.gather_row(0)
    assert _max_error(gathered_k.float().cpu().numpy(), k_b[0].float().cpu().numpy()) < 1e-3
    assert _max_error(gathered_v.float().cpu().numpy(), v_b[0].float().cpu().numpy()) < 1e-3


@CUDA
def test_prefix_cache_suspend_resume_preserves_shared_blocks():
    cache = _make_cache(
        block_size=128, num_pages=48, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=tp.float16,
    )
    manager = VMMPrefixCache(cache)
    tp.manual_seed(139)
    prefix_len = 1024
    tokens = list(range(prefix_len))
    k = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    v = tp.randn(1, 2, prefix_len, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(k[0], v[0], 0)
    manager.register_row_blocks(0, tokens)
    manager.release_row(0)
    cache.suspend()
    assert cache.mapped_bytes == 0
    assert manager.cached_prefix_length(tokens) == prefix_len
    cache.resume()
    matched = manager.adopt_prefix(1, tokens + list(range(5000, 5016)))
    assert matched == prefix_len
    suffix_k = tp.randn(1, 2, 16, 64, dtype=tp.float16, device="cuda:0") * 0.2
    suffix_v = tp.randn(1, 2, 16, 64, dtype=tp.float16, device="cuda:0") * 0.2
    cache.append_row(suffix_k[0], suffix_v[0], 1)
    gathered_k, _ = cache.gather_row(1)
    want_k = np.concatenate(
        [k.float().cpu().numpy()[0], suffix_k.float().cpu().numpy()[0]], axis=1
    )
    assert _max_error(gathered_k.float().cpu().numpy(), want_k) < 2e-3

@CUDA
def test_prefix_cache_multilayer_sharing_and_lru_eviction():
    cache = _make_cache(
        block_size=128, num_pages=12, batch_size=2, num_kv_heads=2, head_dim=64,
        dtype=tp.float16, num_layers=2,
    )
    manager = VMMPrefixCache(cache)
    tp.manual_seed(141)
    tokens_a = list(range(1024))
    prefix_layers = []
    for layer in range(2):
        k = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.2
        v = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.2
        cache.append_row(k[0], v[0], 0, layer_idx=layer)
        prefix_layers.append((k, v))
    assert cache.populated_layers() == (0, 1)
    assert manager.register_row_blocks(0, tokens_a) == 8
    manager.release_row(0)
    for layer in range(2):
        assert manager.cached_prefix_length(tokens_a, layer_idx=layer) == 1024
        assert cache.allocated_pages(layer) == 8

    matched = manager.adopt_prefix(1, tokens_a + list(range(2000, 2016)))
    assert matched == 1024
    assert manager.stats()["requests"] == 1
    assert manager.stats()["prefix_tokens_matched"] == 1024
    for layer in range(2):
        assert cache.row_seq_lengths(layer) == (0, 1024)
        pages = cache.row_pages(1, layer)
        assert len(pages) == 8
        assert all(cache.page_refcount(page, layer) == 2 for page in pages)
    manager.release_row(1)

    tokens_b = list(range(5000, 6024))
    layer_b = []
    for layer in range(2):
        k = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.3
        v = tp.randn(1, 2, 1024, 64, dtype=tp.float16, device="cuda:0") * 0.3
        cache.append_row(k[0], v[0], 1, layer_idx=layer)
        layer_b.append((k, v))
    assert manager.stats()["blocks_evicted"] == 4
    assert manager.stats()["cached_blocks"] == 4
    for layer in range(2):
        assert manager.cached_prefix_length(tokens_a, layer_idx=layer) == 512
        assert manager.cached_prefix_length(tokens_b, layer_idx=layer) == 0
        assert cache.allocated_pages(layer) == 12
        gathered_k, gathered_v = cache.gather_row(1, layer)
        assert _max_error(
            gathered_k.float().cpu().numpy(),
            layer_b[layer][0].float().cpu().numpy()[0],
        ) < 1e-3
        assert _max_error(
            gathered_v.float().cpu().numpy(),
            layer_b[layer][1].float().cpu().numpy()[0],
        ) < 1e-3
