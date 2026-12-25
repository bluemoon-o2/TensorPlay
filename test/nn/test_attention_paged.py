"""Paged key/value attention over the flash and cuDNN contracts.

A page table is an indirection from a sequence's logical KV chunks to rows of a
pool.  The CUDA fused schedules walk the pages directly when the page size
holds their key tile; other page sizes (and CPU calls) gather the named pages
into the packed contiguous layout the composite already reads.  These check
both routes against a float64 reference that applies ``seqused_k`` and the page
table itself, including grouped heads, causal masking, softcap and the public
varlen entry points.
"""

import math

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.nn.attention.varlen import (
    AuxRequest,
    varlen_attn,
    varlen_attn_out,
)


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")
DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _make_case(
    seed,
    q_lengths,
    k_lengths,
    *,
    heads_q=4,
    heads_k=2,
    dim=64,
    page_size=128,
    block_dtype=np.int32,
):
    rng = np.random.RandomState(seed)
    batch = len(q_lengths)
    total_q = int(sum(q_lengths))
    q = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    max_pages = max(1, max((int(k) + page_size - 1) // page_size for k in k_lengths))
    num_pages = batch * max_pages
    k_pool = (rng.randn(num_pages, page_size, heads_k, dim) * 0.3).astype(np.float32)
    v_pool = (rng.randn(num_pages, page_size, heads_k, dim) * 0.3).astype(np.float32)
    table = np.zeros((batch, max_pages), dtype=np.int64)
    for row in range(batch):
        table[row] = rng.permutation(max_pages) + row * max_pages
    # Poison every slot past the live length so a kernel that visits the last
    # partially filled page cannot hide a mask mistake.
    for row, used in enumerate(k_lengths):
        for token in range(int(used), max_pages * page_size):
            page = table[row, token // page_size]
            offset = token % page_size
            k_pool[page, offset] = 50.0
            v_pool[page, offset] = -50.0
    cum_q = np.concatenate([[0], np.cumsum(q_lengths)]).astype(np.int32)
    used = np.asarray(k_lengths, dtype=np.int32)
    cum_k = np.concatenate([[0], np.cumsum(k_lengths)]).astype(np.int32)
    return {
        "q": q,
        "k": k_pool,
        "v": v_pool,
        "table": table.astype(block_dtype),
        "cum_q": cum_q,
        "cum_k": cum_k,
        "used": used,
        "q_lengths": list(q_lengths),
        "k_lengths": list(k_lengths),
        "page_size": page_size,
        "heads_q": heads_q,
        "heads_k": heads_k,
        "dim": dim,
    }


def _reference(case, *, causal=False, scale=None, softcap=None, top_left=False):
    q = case["q"].astype(np.float64)
    k_pool = case["k"].astype(np.float64)
    v_pool = case["v"].astype(np.float64)
    table = case["table"].astype(np.int64)
    used = case["used"].astype(np.int64)
    page_size = case["page_size"]
    heads_q, heads_k, dim = case["heads_q"], case["heads_k"], case["dim"]
    group = heads_q // heads_k
    factor = 1.0 / math.sqrt(dim) if scale is None else float(scale)
    flat_k = k_pool.reshape(-1, heads_k, dim)
    flat_v = v_pool.reshape(-1, heads_k, dim)
    total_q = q.shape[0]
    out = np.zeros_like(q)
    lse = np.full((heads_q, total_q), np.inf, dtype=np.float64)
    start_q = 0
    for row, length_q in enumerate(case["q_lengths"]):
        length_k = int(used[row])
        take = int(length_q)
        if take > 0:
            if length_k > 0:
                pages = (length_k + page_size - 1) // page_size
                page_ids = table[row, :pages]
                slots = (
                    page_ids[:, None] * page_size
                    + np.arange(page_size, dtype=np.int64)[None, :]
                ).reshape(-1)[:length_k]
                k_i = np.repeat(flat_k[slots], group, axis=1).transpose(1, 0, 2)
                v_i = np.repeat(flat_v[slots], group, axis=1).transpose(1, 0, 2)
                q_i = q[start_q : start_q + take].transpose(1, 0, 2)
                logits = q_i @ k_i.transpose(0, 2, 1) * factor
                if softcap is not None and softcap > 0.0:
                    logits = softcap * np.tanh(logits / softcap)
                rows = np.arange(take, dtype=np.float64)[:, None]
                cols = np.arange(length_k, dtype=np.float64)[None, :]
                if causal:
                    diagonal = 0.0 if top_left else float(length_k - take)
                    logits = np.where(cols <= rows + diagonal, logits, -np.inf)
                top = logits.max(axis=-1, keepdims=True)
                dead = np.isneginf(top)
                weights = np.exp(logits - np.where(dead, 0.0, top))
                total = weights.sum(axis=-1, keepdims=True)
                probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
                out[start_q : start_q + take] = (probs @ v_i).transpose(1, 0, 2)
                lse[:, start_q : start_q + take] = np.where(
                    dead[..., 0],
                    np.inf,
                    top[..., 0] + np.log(np.where(dead[..., 0], 1.0, total[..., 0])),
                )
        start_q += take
    return out, lse


def _as_tensor(array, device, dtype=None):
    tensor = tp.tensor(array, device=device)
    return tensor.to(dtype) if dtype is not None else tensor


def _check(got_out, got_lse, want, tol, lse_tol):
    out_error = np.abs(got_out - want[0]).max() / max(1.0, np.abs(want[0]).max())
    assert out_error < tol, out_error
    lse_error = np.abs(got_lse - want[1]).max() / max(1.0, np.abs(want[1]).max())
    assert lse_error < lse_tol, lse_error


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_dtype", [tp.int32, tp.int64])
def test_paged_flash_forward_gathers_pages_without_fused_schedule(device, causal, block_dtype):
    np_dtype = np.int32 if block_dtype == tp.int32 else np.int64
    case = _make_case(
        30, [3, 5, 2], [5, 9, 4], page_size=4, block_dtype=np_dtype,
    )
    want = _reference(case, causal=causal, scale=0.2)
    q = _as_tensor(case["q"], device)
    k = _as_tensor(case["k"], device)
    v = _as_tensor(case["v"], device)
    cum_q = _as_tensor(case["cum_q"], device)
    cum_k = _as_tensor(case["cum_k"], device)
    used = _as_tensor(case["used"], device)
    table = _as_tensor(case["table"], device)
    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, cum_k, max(case["q_lengths"]), max(case["k_lengths"]),
        0.0, causal, False, scale=0.2, seqused_k=used, block_table=table,
    )
    _check(out.double().cpu().numpy(), lse.double().cpu().numpy(), want, 1e-4, 1e-4)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("with_cum_k", [True, False])
@pytest.mark.parametrize("softcap", [None, 2.0])
def test_paged_flash_forward_fused_schedule(dtype, causal, with_cum_k, softcap):
    case = _make_case(
        31, [3, 5, 2], [5, 9, 4], heads_q=4, heads_k=2, dim=64, page_size=128,
    )
    want = _reference(case, causal=causal, scale=0.2, softcap=softcap)
    q = _as_tensor(case["q"], "cuda", dtype)
    k = _as_tensor(case["k"], "cuda", dtype)
    v = _as_tensor(case["v"], "cuda", dtype)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    cum_k = _as_tensor(case["cum_k"], "cuda") if with_cum_k else None
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")
    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, cum_k, max(case["q_lengths"]), max(case["k_lengths"]),
        0.0, causal, False, scale=0.2, seqused_k=used, block_table=table,
        softcap=softcap,
    )
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    _check(
        out.double().cpu().numpy(), lse.double().cpu().numpy(), want,
        tol, 1e-2 if dtype == tp.float16 else 2e-2,
    )


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_prefix_key_lengths_fused_schedule(dtype, packed, causal):
    rng = np.random.RandomState(34)
    heads_q, heads_k, dim, group = 4, 2, 64, 2
    if not packed:
        batch, length_q, length_k = 2, 6, 11
        q = (rng.randn(batch, length_q, heads_q, dim) * 0.3).astype(np.float32)
        k = (rng.randn(batch, length_k, heads_k, dim) * 0.3).astype(np.float32)
        v = (rng.randn(batch, length_k, heads_k, dim) * 0.3).astype(np.float32)
        used_np = np.array([6, 11], dtype=np.int32)
        q_t = _as_tensor(q, "cuda", dtype)
        k_t = _as_tensor(k, "cuda", dtype)
        v_t = _as_tensor(v, "cuda", dtype)
        out, lse, *_ = tp.ops.tp._flash_attention_forward(
            q_t, k_t, v_t, None, None, length_q, length_k, 0.0, causal, False,
            scale=0.2, seqused_k=_as_tensor(used_np, "cuda"),
        )
        out_np = out.double().cpu().numpy()
        lse_np = lse.double().cpu().numpy()
        for row in range(batch):
            keep = int(used_np[row])
            q_r = q[row].transpose(1, 0, 2).astype(np.float64)
            k_r = np.repeat(k[row, :keep].transpose(1, 0, 2).astype(np.float64), group, axis=0)
            v_r = np.repeat(v[row, :keep].transpose(1, 0, 2).astype(np.float64), group, axis=0)
            scores = q_r @ k_r.transpose(0, 2, 1) * 0.2
            if causal:
                rows = np.arange(length_q)[:, None]
                cols = np.arange(keep)[None, :]
                scores = np.where(
                    cols <= rows + (length_k - length_q), scores, -np.inf
                )
            want_out = _softmax_attention(scores, v_r)
            want_lse = _logsumexp(scores)
            error = np.abs(out_np[row] - want_out.transpose(1, 0, 2)).max()
            assert error < (3e-2 if dtype == tp.float16 else 8e-2), (row, error)
            assert np.abs(lse_np[row] - want_lse).max() < (
                2e-2 if dtype == tp.float16 else 4e-2
            )
        return

    q_lengths, k_lengths, used_np = [3, 5], [7, 9], np.array([5, 9], dtype=np.int32)
    total_q, total_k = sum(q_lengths), sum(k_lengths)
    cum_q = np.array([0, 3, 8], dtype=np.int32)
    cum_k = np.array([0, 7, 16], dtype=np.int32)
    q = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        _as_tensor(q, "cuda", dtype), _as_tensor(k, "cuda", dtype),
        _as_tensor(v, "cuda", dtype), _as_tensor(cum_q, "cuda"),
        _as_tensor(cum_k, "cuda"), max(q_lengths), max(k_lengths), 0.0,
        causal, False, scale=0.2, seqused_k=_as_tensor(used_np, "cuda"),
    )
    out_np = out.double().cpu().numpy()
    lse_np = lse.double().cpu().numpy()
    for row, (lq, keep) in enumerate(zip(q_lengths, used_np)):
        start_q, start_k = int(cum_q[row]), int(cum_k[row])
        q_r = q[start_q : start_q + lq].transpose(1, 0, 2).astype(np.float64)
        k_r = np.repeat(
            k[start_k : start_k + keep].transpose(1, 0, 2).astype(np.float64),
            group, axis=0,
        )
        v_r = np.repeat(
            v[start_k : start_k + keep].transpose(1, 0, 2).astype(np.float64),
            group, axis=0,
        )
        scores = q_r @ k_r.transpose(0, 2, 1) * 0.2
        if causal:
            rows = np.arange(lq)[:, None]
            cols = np.arange(keep)[None, :]
            scores = np.where(cols <= rows + (keep - lq), scores, -np.inf)
        want_out = _softmax_attention(scores, v_r)
        want_lse = _logsumexp(scores)
        error = np.abs(
            out_np[start_q : start_q + lq] - want_out.transpose(1, 0, 2)
        ).max()
        assert error < (3e-2 if dtype == tp.float16 else 8e-2), (row, error)
        assert np.abs(
            lse_np[:, start_q : start_q + lq] - want_lse
        ).max() < (2e-2 if dtype == tp.float16 else 4e-2)


def _softmax_attention(scores, values):
    top = scores.max(axis=-1, keepdims=True)
    dead = np.isneginf(top)
    weights = np.exp(scores - np.where(dead, 0.0, top))
    total = weights.sum(axis=-1, keepdims=True)
    probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
    return probs @ values


def _logsumexp(scores):
    top = scores.max(axis=-1, keepdims=True)
    dead = np.isneginf(top)[..., 0]
    total = np.exp(scores - np.where(dead[..., None], 0.0, top)).sum(axis=-1)
    return np.where(dead, np.inf, top[..., 0] + np.log(np.where(dead, 1.0, total)))


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("page_size", [4, 16, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_varlen_attn_paged_cache_and_out_variant(dtype, page_size, causal):
    case = _make_case(
        32, [3, 5, 2], [5, 9, 4], heads_q=4, heads_k=2, dim=64,
        page_size=page_size,
    )
    want = _reference(case, causal=causal, scale=0.2)
    q = _as_tensor(case["q"], "cuda", dtype)
    k = _as_tensor(case["k"], "cuda", dtype)
    v = _as_tensor(case["v"], "cuda", dtype)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    cum_k = _as_tensor(case["cum_k"], "cuda")
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")
    window = (-1, 0) if causal else (-1, -1)
    out, lse = varlen_attn(
        q, k, v, cum_q, cum_k, max(case["q_lengths"]), max(case["k_lengths"]),
        return_aux=AuxRequest(lse=True), scale=0.2, window_size=window,
        enable_gqa=True, seqused_k=used, block_table=table,
    )
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    _check(
        out.double().cpu().numpy(), lse.double().cpu().numpy(), want,
        tol, 1e-2 if dtype == tp.float16 else 2e-2,
    )
    buffer = tp.empty_like(out)
    _, got_lse = varlen_attn_out(
        buffer, q, k, v, cum_q, cum_k, max(case["q_lengths"]),
        max(case["k_lengths"]), return_aux=AuxRequest(lse=True), scale=0.2,
        window_size=window, enable_gqa=True, seqused_k=used, block_table=table,
    )
    _check(
        buffer.double().cpu().numpy(), got_lse.double().cpu().numpy(), want,
        tol, 1e-2 if dtype == tp.float16 else 2e-2,
    )


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("page_size", [4, 128])
def test_paged_cudnn_forward_fused_and_composite(dtype, causal, page_size):
    # Unequal query/key lengths separate the cuDNN contract's top-left causal
    # diagonal from the flash schedule's bottom-right one.  The 128-row page
    # walks pages in the fused schedule, while the smaller page gathers
    # through the composite; both must use the contract's top-left corner.
    case = _make_case(
        33, [4, 6, 3], [7, 9, 5], heads_q=4, heads_k=2, dim=64,
        page_size=page_size,
    )
    want = _reference(case, causal=causal, scale=0.2, top_left=True)
    q = _as_tensor(case["q"], "cuda", dtype)
    k = _as_tensor(case["k"], "cuda", dtype)
    v = _as_tensor(case["v"], "cuda", dtype)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    cum_k = _as_tensor(case["cum_k"], "cuda")
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")
    out, lse, *_ = tp.ops.tp._cudnn_attention_forward(
        q, k, v, None, cum_q, cum_k, max(case["q_lengths"]),
        max(case["k_lengths"]), True, 0.0, causal, False, scale=0.2,
        seqused_k=used, block_table=table,
    )
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    _check(
        out.double().cpu().numpy(), lse.double().cpu().numpy(), want,
        tol, 1e-2 if dtype == tp.float16 else 2e-2,
    )


@CUDA
@pytest.mark.parametrize("page_size", [1, 7, 16, 32, 48, 64, 96, 128, 256])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_paged_flash_forward_arbitrary_page_size_multi_tile(page_size, dtype, causal):
    """Fused paged FlashAttention across arbitrary page sizes (both < kBlockN
    and non-multiples of kBlockN) spanning multiple key tiles and page boundaries."""
    case = _make_case(
        100 + page_size,
        [1, 19, 71],
        [137, 265, 300],
        heads_q=6,
        heads_k=2,
        dim=64,
        page_size=page_size,
    )
    want = _reference(case, causal=causal, scale=0.125)
    q = _as_tensor(case["q"], "cuda", dtype)
    k = _as_tensor(case["k"], "cuda", dtype)
    v = _as_tensor(case["v"], "cuda", dtype)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")

    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, None, max(case["q_lengths"]), max(case["k_lengths"]),
        0.0, causal, False, scale=0.125, seqused_k=used, block_table=table,
    )
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    lse_tol = 1e-2 if dtype == tp.float16 else 3e-2
    _check(out.double().cpu().numpy(), lse.double().cpu().numpy(), want, tol, lse_tol)


@CUDA
@pytest.mark.parametrize("head_dim", [32, 64, 96, 128, 192, 256])
@pytest.mark.parametrize("page_size", [16, 48, 64])
def test_paged_flash_forward_arbitrary_page_size_all_head_dims(head_dim, page_size):
    """Fused paged FlashAttention for every supported head dimension at non-128 page sizes."""
    case = _make_case(
        200 + head_dim + page_size,
        [1, 17],
        [150, 210],
        heads_q=4,
        heads_k=2,
        dim=head_dim,
        page_size=page_size,
    )
    want = _reference(case, causal=True, softcap=10.0)
    q = _as_tensor(case["q"], "cuda", tp.float16)
    k = _as_tensor(case["k"], "cuda", tp.float16)
    v = _as_tensor(case["v"], "cuda", tp.float16)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")

    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, None, max(case["q_lengths"]), max(case["k_lengths"]),
        0.0, True, False, seqused_k=used, block_table=table, softcap=10.0,
    )
    _check(out.double().cpu().numpy(), lse.double().cpu().numpy(), want, 4e-2, 2e-2)


@CUDA
@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_paged_flash_arbitrary_page_size_stays_fused_no_gather(page_size):
    """Verify small page_size uses the fused paged kernel directly without
    materializing an O(T_k) gathered KV buffer or O(T^2) attention matrix."""
    case = _make_case(
        300 + page_size,
        [1, 1],
        [4096, 3072],
        heads_q=8,
        heads_k=2,
        dim=128,
        page_size=page_size,
    )
    q = _as_tensor(case["q"], "cuda", tp.float16)
    k = _as_tensor(case["k"], "cuda", tp.float16)
    v = _as_tensor(case["v"], "cuda", tp.float16)
    cum_q = _as_tensor(case["cum_q"], "cuda")
    used = _as_tensor(case["used"], "cuda")
    table = _as_tensor(case["table"], "cuda")

    # Warmup once
    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, None, 1, 4096,
        0.0, True, False, seqused_k=used, block_table=table,
    )
    tp.cuda.synchronize()
    tp.cuda.reset_peak_memory_stats()
    base_alloc = tp.cuda.memory_allocated()

    out, lse, *_ = tp.ops.tp._flash_attention_forward(
        q, k, v, cum_q, None, 1, 4096,
        0.0, True, False, seqused_k=used, block_table=table,
    )
    tp.cuda.synchronize()
    peak_delta = tp.cuda.max_memory_allocated() - base_alloc
    assert peak_delta < 2 * 1024 * 1024, (
        f"page_size={page_size} allocated {peak_delta} bytes (likely fell back to gather)"
    )
    want = _reference(case, causal=True)
    _check(out.double().cpu().numpy(), lse.double().cpu().numpy(), want, 4e-2, 2e-2)

