"""RMSNorm forward and backward as single-pass row kernels.

The forward pass reads a row once into registers, reduces the mean square
across the block, and writes the scaled row back.  The backward pass keeps a
per-thread weight gradient in registers while it walks a strided set of rows,
so the whole pass costs three row reads, one row write, and one partial buffer
per block that a caller sums afterwards.  A row too wide for the registers is
walked twice, and what shared memory can hold of it between the walks is not
read again; where only one of the two rows read fits there, the other is kept
in registers instead.
"""

from __future__ import annotations

import tensorplay as tp

import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr

from ._prims import (
    REGISTERS_PER_SM,
    block_sum,
    column_sum,
    compile_cached,
    fake_tensor,
    staging_plan,
    stream_atoms,
    tail_predicate,
    threads_for_row,
    tiled_copy_for,
    vector_length,
)

DTYPE_MAP = {
    tp.float16: cutlass.Float16,
    tp.bfloat16: cutlass.BFloat16,
    tp.float32: cutlass.Float32,
}


class RmsNormFwd:
    def __init__(self, dtype, n: int, threads: int, vec: int, out_dtype=None):
        self.dtype = dtype
        self.out_dtype = dtype if out_dtype is None else out_dtype
        self.n = n
        self.threads = threads
        self.vec = vec
        self.chunks = (n // vec + threads - 1) // threads
        self.tiler_n = vec * self.chunks * threads
        self.num_warps = threads // 32

    @cute.jit
    def __call__(self, x, w, out, rstd, eps, stream):
        atom, tiled_copy = tiled_copy_for(x.element_type, self.threads, self.vec)
        load, store = stream_atoms(x.element_type, self.vec)
        if const_expr(self.out_dtype == self.dtype):
            tiled_copy_out = tiled_copy
            store_out = store
        else:
            _, tiled_copy_out = tiled_copy_for(out.element_type, self.threads, self.vec)
            _, store_out = stream_atoms(out.element_type, self.vec)
        self.kernel(
            x, w, out, rstd, eps, atom, load, store_out,
            tiled_copy, tiled_copy_out, self.tiler_n,
        ).launch(
            grid=[x.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self, x, w, out, rstd, eps, atom, load, store_out,
        tiled_copy, tiled_copy_out, tiler_n: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = self.n
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout(self.num_warps), byte_alignment=4)

        w2 = cute.make_tensor(w.iterator, cute.make_layout((1, n), stride=(0, 1)))
        thr = tiled_copy.get_slice(tidx)
        thr_out = thr if const_expr(self.out_dtype == self.dtype) else tiled_copy_out.get_slice(tidx)
        gX = thr.partition_S(cute.local_tile(x, (1, tiler_n), (bidx, 0)))
        gW = thr.partition_S(cute.local_tile(w2, (1, tiler_n), (0, 0)))
        gO = thr_out.partition_D(cute.local_tile(out, (1, tiler_n), (bidx, 0)))
        gR = cute.local_tile(rstd, (1,), (bidx,))

        pred = tail_predicate(thr, tiler_n, n) if const_expr(tiler_n != n) else None
        pred_out = (
            pred
            if const_expr(self.out_dtype == self.dtype or tiler_n == n)
            else tail_predicate(thr_out, tiler_n, n)
        )
        rX = cute.make_rmem_tensor_like(gX)
        rW = cute.make_rmem_tensor_like(gW)
        # Positions past the row are neutral for the sum of squares and are
        # never stored, so zero is the right starting value.  Only the last
        # chunk can reach past the row, so only it is seeded.
        if const_expr(pred is not None):
            rX[None, None, self.chunks - 1].fill(0.0)
            rW[None, None, self.chunks - 1].fill(0.0)
        cute.copy(load, gX, rX, pred=pred)
        cute.copy(atom, gW, rW, pred=pred)

        v = rX.load().to(Float32)
        flat = v.reshape((cute.size(rX),))
        total = block_sum(
            (flat * flat).reduce(cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0),
            buf,
            self.num_warps,
        )
        scale = cute.math.rsqrt(total / n + eps)
        y = v * scale * rW.load().to(Float32)
        if const_expr(self.out_dtype == self.dtype):
            # The row is dead once it has been scaled, so the output goes back over
            # it and the block keeps one row of registers rather than two.
            rX.store(y.to(rX.element_type))
            cute.copy(store_out, rX, gO, pred=pred_out)
        else:
            rO = cute.make_rmem_tensor_like(gO)
            rO.store(y.to(rO.element_type))
            cute.copy(store_out, rO, gO, pred=pred_out)
        if tidx == 0:
            gR[0] = scale


class AddRmsNormFwd:
    """Fused residual add + RMSNorm forward in a single register-resident pass.

    Reads ``a``, ``b`` and ``w`` once, writes ``res = a + b``, reduces the row
    mean square from registers, and writes ``out = rms_norm(res, w, eps)`` and
    ``rstd`` without round-tripping ``res`` through global memory.  Supports
    homogeneous dtypes, mixed-precision residual adds (``a``/``w`` float32 with
    ``b`` float16/bfloat16), and fused output narrowing (``out`` float16/bfloat16).
    """

    def __init__(self, dtype, n: int, threads: int, vec: int, b_dtype=None, out_dtype=None):
        self.dtype = dtype
        self.b_dtype = dtype if b_dtype is None else b_dtype
        self.out_dtype = dtype if out_dtype is None else out_dtype
        self.n = n
        self.threads = threads
        self.vec = vec
        self.chunks = (n // vec + threads - 1) // threads
        self.tiler_n = vec * self.chunks * threads
        self.num_warps = threads // 32

    @cute.jit
    def __call__(self, a, b, w, res, out, rstd, eps, stream):
        atom, tiled_copy = tiled_copy_for(a.element_type, self.threads, self.vec)
        load, store = stream_atoms(a.element_type, self.vec)
        if const_expr(self.b_dtype == self.dtype):
            tiled_copy_b = tiled_copy
            load_b = load
        else:
            _, tiled_copy_b = tiled_copy_for(b.element_type, self.threads, self.vec)
            load_b, _ = stream_atoms(b.element_type, self.vec)
        if const_expr(self.out_dtype == self.dtype):
            tiled_copy_out = tiled_copy
            store_out = store
        else:
            _, tiled_copy_out = tiled_copy_for(out.element_type, self.threads, self.vec)
            _, store_out = stream_atoms(out.element_type, self.vec)
        self.kernel(
            a, b, w, res, out, rstd, eps, atom, load, load_b, store, store_out,
            tiled_copy, tiled_copy_b, tiled_copy_out, self.tiler_n,
        ).launch(
            grid=[a.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self, a, b, w, res, out, rstd, eps, atom, load, load_b, store, store_out,
        tiled_copy, tiled_copy_b, tiled_copy_out, tiler_n: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = self.n
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout(self.num_warps), byte_alignment=4)

        w2 = cute.make_tensor(w.iterator, cute.make_layout((1, n), stride=(0, 1)))
        thr = tiled_copy.get_slice(tidx)
        thr_b = thr if const_expr(self.b_dtype == self.dtype) else tiled_copy_b.get_slice(tidx)
        thr_out = thr if const_expr(self.out_dtype == self.dtype) else tiled_copy_out.get_slice(tidx)
        gA = thr.partition_S(cute.local_tile(a, (1, tiler_n), (bidx, 0)))
        gB = thr_b.partition_S(cute.local_tile(b, (1, tiler_n), (bidx, 0)))
        gW = thr.partition_S(cute.local_tile(w2, (1, tiler_n), (0, 0)))
        gRes = thr.partition_D(cute.local_tile(res, (1, tiler_n), (bidx, 0)))
        gO = thr_out.partition_D(cute.local_tile(out, (1, tiler_n), (bidx, 0)))
        gR = cute.local_tile(rstd, (1,), (bidx,))

        pred = tail_predicate(thr, tiler_n, n) if const_expr(tiler_n != n) else None
        pred_b = (
            pred
            if const_expr(self.b_dtype == self.dtype or tiler_n == n)
            else tail_predicate(thr_b, tiler_n, n)
        )
        pred_out = (
            pred
            if const_expr(self.out_dtype == self.dtype or tiler_n == n)
            else tail_predicate(thr_out, tiler_n, n)
        )
        rA = cute.make_rmem_tensor_like(gA)
        rB = cute.make_rmem_tensor_like(gB)
        rW = cute.make_rmem_tensor_like(gW)
        if const_expr(pred is not None):
            rA[None, None, self.chunks - 1].fill(0.0)
            rB[None, None, self.chunks - 1].fill(0.0)
            rW[None, None, self.chunks - 1].fill(0.0)
        cute.copy(load, gA, rA, pred=pred)
        cute.copy(load_b, gB, rB, pred=pred_b)
        cute.copy(atom, gW, rW, pred=pred)

        s = rA.load().to(Float32) + rB.load().to(Float32)
        s_out = s.to(rA.element_type)
        rA.store(s_out)
        cute.copy(store, rA, gRes, pred=pred)
        # Normalise the rounded residual value so the output matches
        # ``rms_norm(a + b)`` to the last bit in fp16/bf16.
        v = s_out.to(Float32)
        flat = v.reshape((cute.size(rA),))
        total = block_sum(
            (flat * flat).reduce(cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0),
            buf,
            self.num_warps,
        )
        scale = cute.math.rsqrt(total / n + eps)
        y = v * scale * rW.load().to(Float32)
        if const_expr(self.out_dtype == self.dtype):
            rA.store(y.to(rA.element_type))
            cute.copy(store_out, rA, gO, pred=pred_out)
        else:
            rO = cute.make_rmem_tensor_like(gO)
            rO.store(y.to(rO.element_type))
            cute.copy(store_out, rO, gO, pred=pred_out)
        if tidx == 0:
            gR[0] = scale


#: Row elements per thread the backwards pass keeps in registers.  A row that
#: needs more is walked twice instead, which costs two extra row reads but
#: keeps the working set small enough to stay in registers.
RESIDENT_BUDGET = 16


class RmsNormBwd:
    def __init__(self, dtype, n: int, threads: int, vec: int, blocks: int):
        self.dtype = dtype
        self.n = n
        self.threads = threads
        self.vec = vec
        self.blocks = blocks
        self.chunks = (n // vec + threads - 1) // threads
        self.tiler_n = vec * self.chunks * threads
        self.num_warps = threads // 32
        self.resident = self.chunks * vec <= RESIDENT_BUDGET
        # The second walk needs the row and its incoming gradient, so staging
        # both is what turns the walk into a shared-memory read.  One array
        # still saves one pass over global memory; the block runs alone on its
        # SM either way, because the grid is the SM count.
        self.stage = (
            0
            if self.resident
            else staging_plan(self.tiler_n * (dtype.width // 8), self.num_warps * 4)
        )
        # Where only one of the two rows fits in shared memory, the other can be
        # kept in registers instead of read again.  The weight-gradient
        # accumulator, the held row, one chunk of each vector read and their
        # float32 products are then live across both walks at once, and a block
        # may spend only its share of the SM register file on them.  Past that
        # the compiler parks the held row in local memory, which measures worse
        # than reading it from global memory a second time.
        self.hold = self.stage == 1 and (
            self.chunks * self.vec * (4 + dtype.width // 8)
            + self.vec * (3 * (dtype.width // 8) + 16)
            + 64
            <= 4 * REGISTERS_PER_SM / self.threads
        )

    @cute.jit
    def __call__(self, x, w, dout, rstd, dx, dw_partial, stream):
        atom, tiled_copy = tiled_copy_for(x.element_type, self.threads, self.vec)
        atom32 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=self.vec * 32
        )
        self.kernel(
            x, w, dout, rstd, dx, dw_partial, atom, atom32, tiled_copy, self.tiler_n
        ).launch(grid=[self.blocks, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, x, w, dout, rstd, dx, dw_partial, atom, atom32, tiled_copy,
               tiler_n: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = self.n
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout(self.num_warps), byte_alignment=4)

        w2 = cute.make_tensor(w.iterator, cute.make_layout((1, n), stride=(0, 1)))
        thr = tiled_copy.get_slice(tidx)
        gW = thr.partition_S(cute.local_tile(w2, (1, tiler_n), (0, 0)))
        gP = thr.partition_D(cute.local_tile(dw_partial, (1, tiler_n), (bidx, 0)))
        rows = x.shape[0]
        proto = thr.partition_S(cute.local_tile(x, (1, tiler_n), (0, 0)))

        pred = tail_predicate(thr, tiler_n, n) if const_expr(tiler_n != n) else None
        iters = cute.ceil_div(rows - bidx, self.blocks)

        if const_expr(self.resident):
            rX = cute.make_rmem_tensor_like(proto)
            rO = cute.make_rmem_tensor_like(proto)
            rW = cute.make_rmem_tensor_like(gW)
            rP = cute.make_rmem_tensor_like(gP)
            rW.fill(0.0)
            cute.copy(atom, gW, rW, pred=pred)
            # A no-op round trip pins the weights in registers across the row loop.
            rW.store((rW.load().to(Float32) + Float32(0.0)).to(rW.element_type))
            rP.fill(0.0)

            for i in cutlass.range(iters):
                row = bidx + i * self.blocks
                gX = thr.partition_S(cute.local_tile(x, (1, tiler_n), (row, 0)))
                gO = thr.partition_S(cute.local_tile(dout, (1, tiler_n), (row, 0)))
                gD = thr.partition_D(cute.local_tile(dx, (1, tiler_n), (row, 0)))
                # Positions past the row are neutral for both accumulations
                # below and are never stored, so zero is the right starting
                # value.
                rX.fill(0.0)
                rO.fill(0.0)
                cute.copy(atom, gX, rX, pred=pred)
                cute.copy(atom, gO, rO, pred=pred)
                inv = rstd[row]
                xv = rX.load().to(Float32)
                dv = rO.load().to(Float32)
                xh = xv * inv
                wdy = dv * rW.load().to(Float32)
                flat_x = xh.reshape((cute.size(rX),))
                flat_d = wdy.reshape((cute.size(rO),))
                c1 = block_sum(
                    (flat_x * flat_d).reduce(
                        cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                    ),
                    buf,
                    self.num_warps,
                ) / n
                out = (wdy - xh * c1) * inv
                # The row of inputs is dead once the gradient is formed, so the
                # gradient is written back over it.
                rX.store(out.to(rX.element_type))
                cute.copy(atom, rX, gD, pred=pred)
                rP.store(rP.load() + dv * xh)
            cute.copy(atom32, rP, gP, pred=pred)
        else:
            # Wide rows are walked twice instead of held: the first walk folds
            # the row into the reduction and the weight gradient, the second
            # rebuilds each element and writes the input gradient.  Whatever of
            # the row shared memory can hold is read from there the second
            # time, so only what cannot escape costs another pass.
            stage_layout = cute.make_layout((1, tiler_n), stride=(0, 1))
            stage_x = stage_d = None
            if const_expr(self.stage >= 1):
                stage_x = smem.allocate_tensor(self.dtype, stage_layout, byte_alignment=16)
            if const_expr(self.stage >= 2):
                stage_d = smem.allocate_tensor(self.dtype, stage_layout, byte_alignment=16)
            sX = (thr.partition_S(cute.local_tile(stage_x, (1, tiler_n), (0, 0)))
                  if const_expr(self.stage >= 1) else None)
            sD = (thr.partition_S(cute.local_tile(stage_d, (1, tiler_n), (0, 0)))
                  if const_expr(self.stage >= 2) else None)

            rX = cute.make_rmem_tensor_like(proto[None, None, 0])
            rO = cute.make_rmem_tensor_like(proto[None, None, 0])
            rW = cute.make_rmem_tensor_like(gW[None, None, 0])
            rH = cute.make_rmem_tensor_like(proto) if const_expr(self.hold) else None
            rP = [cute.make_rmem_tensor_like(gP[None, None, k]) for k in range(self.chunks)]
            for k in cutlass.range_constexpr(self.chunks):
                rP[k].fill(0.0)

            for i in cutlass.range(iters):
                row = bidx + i * self.blocks
                gX = thr.partition_S(cute.local_tile(x, (1, tiler_n), (row, 0)))
                gO = thr.partition_S(cute.local_tile(dout, (1, tiler_n), (row, 0)))
                gD = thr.partition_D(cute.local_tile(dx, (1, tiler_n), (row, 0)))
                inv = rstd[row]
                dot = Float32(0.0)
                for k in cutlass.range_constexpr(self.chunks):
                    p = None if pred is None else pred[None, None, k]
                    cute.copy(atom, gX[None, None, k], rX, pred=p)
                    if const_expr(self.hold):
                        cute.copy(atom, gO[None, None, k], rH[None, None, k], pred=p)
                        dv = rH[None, None, k].load().to(Float32).reshape((self.vec,))
                    else:
                        cute.copy(atom, gO[None, None, k], rO, pred=p)
                        dv = rO.load().to(Float32).reshape((self.vec,))
                    cute.copy(atom, gW[None, None, k], rW, pred=p)
                    if const_expr(self.stage >= 1):
                        cute.copy(atom, rX, sX[None, None, k], pred=p)
                    if const_expr(self.stage >= 2):
                        cute.copy(atom, rO, sD[None, None, k], pred=p)
                    col = tidx * self.vec + k * self.threads * self.vec
                    if col < n:
                        v = rX.load().to(Float32).reshape((self.vec,))
                        wv = rW.load().to(Float32).reshape((self.vec,))
                        dot += (v * dv * wv).reduce(
                            cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                        )
                        pk = rP[k].load()
                        rP[k].store(pk + (dv * v * inv).reshape(pk.shape))
                c1 = block_sum(dot, buf, self.num_warps) * inv / n
                # No warp may read a staged row back before every warp has
                # written it.
                cute.arch.barrier()
                for k in cutlass.range_constexpr(self.chunks):
                    p = None if pred is None else pred[None, None, k]
                    col = tidx * self.vec + k * self.threads * self.vec
                    if const_expr(self.stage >= 1):
                        cute.copy(atom, sX[None, None, k], rX, pred=p)
                    else:
                        cute.copy(atom, gX[None, None, k], rX, pred=p)
                    if const_expr(self.stage >= 2):
                        cute.copy(atom, sD[None, None, k], rO, pred=p)
                    elif not const_expr(self.hold):
                        cute.copy(atom, gO[None, None, k], rO, pred=p)
                    cute.copy(atom, gW[None, None, k], rW, pred=p)
                    if col < n:
                        v = rX.load().to(Float32).reshape((self.vec,))
                        if const_expr(self.hold):
                            dv = rH[None, None, k].load().to(Float32).reshape((self.vec,))
                        else:
                            dv = rO.load().to(Float32).reshape((self.vec,))
                        wv = rW.load().to(Float32).reshape((self.vec,))
                        out = (dv * wv - v * inv * c1) * inv
                        rO.store(out.to(rO.element_type))
                        cute.copy(atom, rO, gD[None, None, k], pred=p)
                # The next row overwrites the stage, so no thread may still be
                # reading this one.
                if const_expr(self.stage >= 1):
                    cute.arch.barrier()
            for k in cutlass.range_constexpr(self.chunks):
                p = None if pred is None else pred[None, None, k]
                cute.copy(atom32, rP[k], gP[None, None, k], pred=p)


class AddRmsNormBwd:
    """Fused RMSNorm backward + residual gradient add in a single pass.

    Computes ``dx_total = rmsnorm_bwd_dx(x, w, dout, rstd) + dres`` and
    ``dw_partial`` without materializing the intermediate ``dx_norm`` tensor
    or launching a separate residual-add kernel.
    """

    def __init__(self, dtype, n: int, threads: int, vec: int, blocks: int):
        self.dtype = dtype
        self.n = n
        self.threads = threads
        self.vec = vec
        self.blocks = blocks
        self.chunks = (n // vec + threads - 1) // threads
        self.tiler_n = vec * self.chunks * threads
        self.num_warps = threads // 32
        self.resident = self.chunks * vec <= RESIDENT_BUDGET
        self.stage = (
            0
            if self.resident
            else staging_plan(self.tiler_n * (dtype.width // 8), self.num_warps * 4)
        )
        self.hold = self.stage == 1 and (
            self.chunks * self.vec * (4 + dtype.width // 8)
            + self.vec * (3 * (dtype.width // 8) + 16)
            + 64
            <= 4 * REGISTERS_PER_SM / self.threads
        )

    @cute.jit
    def __call__(self, x, w, dout, dres, rstd, dx, dw_partial, stream):
        atom, tiled_copy = tiled_copy_for(x.element_type, self.threads, self.vec)
        atom32 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=self.vec * 32
        )
        self.kernel(
            x, w, dout, dres, rstd, dx, dw_partial, atom, atom32, tiled_copy, self.tiler_n
        ).launch(grid=[self.blocks, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, x, w, dout, dres, rstd, dx, dw_partial, atom, atom32, tiled_copy,
               tiler_n: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = self.n
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout(self.num_warps), byte_alignment=4)

        w2 = cute.make_tensor(w.iterator, cute.make_layout((1, n), stride=(0, 1)))
        thr = tiled_copy.get_slice(tidx)
        gW = thr.partition_S(cute.local_tile(w2, (1, tiler_n), (0, 0)))
        gP = thr.partition_D(cute.local_tile(dw_partial, (1, tiler_n), (bidx, 0)))
        rows = x.shape[0]
        proto = thr.partition_S(cute.local_tile(x, (1, tiler_n), (0, 0)))

        pred = tail_predicate(thr, tiler_n, n) if const_expr(tiler_n != n) else None
        iters = cute.ceil_div(rows - bidx, self.blocks)

        if const_expr(self.resident):
            rX = cute.make_rmem_tensor_like(proto)
            rO = cute.make_rmem_tensor_like(proto)
            rW = cute.make_rmem_tensor_like(gW)
            rP = cute.make_rmem_tensor_like(gP)
            rW.fill(0.0)
            cute.copy(atom, gW, rW, pred=pred)
            rW.store((rW.load().to(Float32) + Float32(0.0)).to(rW.element_type))
            rP.fill(0.0)

            for i in cutlass.range(iters):
                row = bidx + i * self.blocks
                gX = thr.partition_S(cute.local_tile(x, (1, tiler_n), (row, 0)))
                gO = thr.partition_S(cute.local_tile(dout, (1, tiler_n), (row, 0)))
                gR = thr.partition_S(cute.local_tile(dres, (1, tiler_n), (row, 0)))
                gD = thr.partition_D(cute.local_tile(dx, (1, tiler_n), (row, 0)))
                rX.fill(0.0)
                rO.fill(0.0)
                cute.copy(atom, gX, rX, pred=pred)
                cute.copy(atom, gO, rO, pred=pred)
                inv = rstd[row]
                xv = rX.load().to(Float32)
                dv = rO.load().to(Float32)
                xh = xv * inv
                wdy = dv * rW.load().to(Float32)
                flat_x = xh.reshape((cute.size(rX),))
                flat_d = wdy.reshape((cute.size(rO),))
                c1 = block_sum(
                    (flat_x * flat_d).reduce(
                        cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                    ),
                    buf,
                    self.num_warps,
                ) / n
                # Reuse rO (dv is already in float32 registers) to load dres.
                cute.copy(atom, gR, rO, pred=pred)
                out = (wdy - xh * c1) * inv + rO.load().to(Float32)
                rX.store(out.to(rX.element_type))
                cute.copy(atom, rX, gD, pred=pred)
                rP.store(rP.load() + dv * xh)
            cute.copy(atom32, rP, gP, pred=pred)
        else:
            stage_layout = cute.make_layout((1, tiler_n), stride=(0, 1))
            stage_x = stage_d = None
            if const_expr(self.stage >= 1):
                stage_x = smem.allocate_tensor(self.dtype, stage_layout, byte_alignment=16)
            if const_expr(self.stage >= 2):
                stage_d = smem.allocate_tensor(self.dtype, stage_layout, byte_alignment=16)
            sX = (thr.partition_S(cute.local_tile(stage_x, (1, tiler_n), (0, 0)))
                  if const_expr(self.stage >= 1) else None)
            sD = (thr.partition_S(cute.local_tile(stage_d, (1, tiler_n), (0, 0)))
                  if const_expr(self.stage >= 2) else None)

            rX = cute.make_rmem_tensor_like(proto[None, None, 0])
            rO = cute.make_rmem_tensor_like(proto[None, None, 0])
            rW = cute.make_rmem_tensor_like(gW[None, None, 0])
            rH = cute.make_rmem_tensor_like(proto) if const_expr(self.hold) else None
            rP = [cute.make_rmem_tensor_like(gP[None, None, k]) for k in range(self.chunks)]
            for k in cutlass.range_constexpr(self.chunks):
                rP[k].fill(0.0)

            for i in cutlass.range(iters):
                row = bidx + i * self.blocks
                gX = thr.partition_S(cute.local_tile(x, (1, tiler_n), (row, 0)))
                gO = thr.partition_S(cute.local_tile(dout, (1, tiler_n), (row, 0)))
                gR = thr.partition_S(cute.local_tile(dres, (1, tiler_n), (row, 0)))
                gD = thr.partition_D(cute.local_tile(dx, (1, tiler_n), (row, 0)))
                inv = rstd[row]
                dot = Float32(0.0)
                for k in cutlass.range_constexpr(self.chunks):
                    p = None if pred is None else pred[None, None, k]
                    cute.copy(atom, gX[None, None, k], rX, pred=p)
                    if const_expr(self.hold):
                        cute.copy(atom, gO[None, None, k], rH[None, None, k], pred=p)
                        dv = rH[None, None, k].load().to(Float32).reshape((self.vec,))
                    else:
                        cute.copy(atom, gO[None, None, k], rO, pred=p)
                        dv = rO.load().to(Float32).reshape((self.vec,))
                    cute.copy(atom, gW[None, None, k], rW, pred=p)
                    if const_expr(self.stage >= 1):
                        cute.copy(atom, rX, sX[None, None, k], pred=p)
                    if const_expr(self.stage >= 2):
                        cute.copy(atom, rO, sD[None, None, k], pred=p)
                    col = tidx * self.vec + k * self.threads * self.vec
                    if col < n:
                        v = rX.load().to(Float32).reshape((self.vec,))
                        wv = rW.load().to(Float32).reshape((self.vec,))
                        dot += (v * dv * wv).reduce(
                            cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                        )
                        pk = rP[k].load()
                        rP[k].store(pk + (dv * v * inv).reshape(pk.shape))
                c1 = block_sum(dot, buf, self.num_warps) * inv / n
                cute.arch.barrier()
                for k in cutlass.range_constexpr(self.chunks):
                    p = None if pred is None else pred[None, None, k]
                    col = tidx * self.vec + k * self.threads * self.vec
                    if const_expr(self.stage >= 1):
                        cute.copy(atom, sX[None, None, k], rX, pred=p)
                    else:
                        cute.copy(atom, gX[None, None, k], rX, pred=p)
                    if const_expr(self.stage >= 2):
                        cute.copy(atom, sD[None, None, k], rO, pred=p)
                    elif not const_expr(self.hold):
                        cute.copy(atom, gO[None, None, k], rO, pred=p)
                    cute.copy(atom, gW[None, None, k], rW, pred=p)
                    if col < n:
                        v = rX.load().to(Float32).reshape((self.vec,))
                        if const_expr(self.hold):
                            dv = rH[None, None, k].load().to(Float32).reshape((self.vec,))
                        else:
                            dv = rO.load().to(Float32).reshape((self.vec,))
                        wv = rW.load().to(Float32).reshape((self.vec,))
                        cute.copy(atom, gR[None, None, k], rX, pred=p)
                        rv = rX.load().to(Float32).reshape((self.vec,))
                        out = (dv * wv - v * inv * c1) * inv + rv
                        rO.store(out.to(rO.element_type))
                        cute.copy(atom, rO, gD[None, None, k], pred=p)
                if const_expr(self.stage >= 1):
                    cute.arch.barrier()
            for k in cutlass.range_constexpr(self.chunks):
                p = None if pred is None else pred[None, None, k]
                cute.copy(atom32, rP[k], gP[None, None, k], pred=p)


_fwd_cache: dict = {}
_bwd_cache: dict = {}
_add_bwd_cache: dict = {}
_fwd_fast: dict = {}
_add_fwd_fast: dict = {}
_bwd_fast: dict = {}
_add_bwd_fast: dict = {}
_eps_f32_cache: dict = {}
_sm_count: int | None = None
_empty_strided = tp._C.empty_strided


def _eps_f32(eps: float):
    val = _eps_f32_cache.get(eps)
    if val is None:
        val = Float32(eps)
        if len(_eps_f32_cache) < 64:
            _eps_f32_cache[eps] = val
    return val


def _multiprocessors() -> int:
    global _sm_count
    if _sm_count is None:
        _sm_count = tp.cuda.get_device_properties("cuda").multi_processor_count
    return _sm_count


def rmsnorm_fwd(x: tp.Tensor, weight: tp.Tensor, eps: float = 1e-6,
                threads: int | None = None, out_dtype=None):
    """Normalise each row of ``x`` by its root mean square, scaled by ``weight``."""

    m, n = x.shape
    dtype = x.dtype
    eff_out_dtype = dtype if out_dtype is None else out_dtype
    dev = x.device
    out = _empty_strided((m, n), (n, 1), dtype=eff_out_dtype, device=dev)
    rstd = _empty_strided((m,), (1,), dtype=tp.float32, device=dev)
    if threads is None:
        entry = _fwd_fast.get((n, dtype, eff_out_dtype))
        if entry is not None and entry[0] in _fwd_cache:
            entry[1](x, weight, out, rstd, _eps_f32(eps))
            return out, rstd
    cutlass_dtype = DTYPE_MAP[dtype]
    cutlass_out_dtype = DTYPE_MAP[eff_out_dtype]
    vec = vector_length(n, cutlass_dtype.width)
    eff_threads = threads
    if eff_threads is None:
        eff_threads = min(512, threads_for_row(n, cutlass_dtype.width, budget=16))
        if n > 48 * eff_threads:
            eff_threads //= 2

    def build():
        return cute.compile(
            RmsNormFwd(cutlass_dtype, n, eff_threads, vec, out_dtype=cutlass_out_dtype),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_dtype, (n,), vec),
            fake_tensor(cutlass_out_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (cute.sym_int(),), 1),
            Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    cache_key = (n, dtype, eff_out_dtype, eff_threads, vec)
    fn = compile_cached(_fwd_cache, cache_key, build)
    if threads is None:
        _fwd_fast[(n, dtype, eff_out_dtype)] = (cache_key, fn)
    fn(x, weight, out, rstd, _eps_f32(eps))
    return out, rstd


_add_fwd_cache: dict = {}


def add_rmsnorm_fwd(
    a: tp.Tensor, b: tp.Tensor, weight: tp.Tensor, eps: float = 1e-6,
    threads: int | None = None, out_dtype=None,
):
    """Compute ``res = a + b`` and ``rms_norm(res, weight, eps)`` in one kernel."""

    m, n = a.shape
    dtype = a.dtype
    b_dtype = b.dtype
    eff_out_dtype = dtype if out_dtype is None else out_dtype
    dev = a.device
    res = _empty_strided((m, n), (n, 1), dtype=dtype, device=dev)
    out = _empty_strided((m, n), (n, 1), dtype=eff_out_dtype, device=dev)
    rstd = _empty_strided((m,), (1,), dtype=tp.float32, device=dev)
    if threads is None:
        entry = _add_fwd_fast.get((n, dtype, b_dtype, eff_out_dtype))
        if entry is not None and entry[0] in _add_fwd_cache:
            entry[1](a, b, weight, res, out, rstd, _eps_f32(eps))
            return res, out, rstd
    cutlass_dtype = DTYPE_MAP[dtype]
    cutlass_b_dtype = DTYPE_MAP[b_dtype]
    cutlass_out_dtype = DTYPE_MAP[eff_out_dtype]
    vec = vector_length(n, cutlass_dtype.width)
    eff_threads = threads
    if eff_threads is None:
        eff_threads = min(512, threads_for_row(n, cutlass_dtype.width, budget=16))
        if n > 48 * eff_threads:
            eff_threads //= 2

    def build():
        return cute.compile(
            AddRmsNormFwd(
                cutlass_dtype, n, eff_threads, vec,
                b_dtype=cutlass_b_dtype, out_dtype=cutlass_out_dtype,
            ),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_b_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_dtype, (n,), vec),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_out_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (cute.sym_int(),), 1),
            Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    cache_key = (n, dtype, b_dtype, eff_out_dtype, eff_threads, vec)
    fn = compile_cached(_add_fwd_cache, cache_key, build)
    if threads is None:
        _add_fwd_fast[(n, dtype, b_dtype, eff_out_dtype)] = (cache_key, fn)
    fn(a, b, weight, res, out, rstd, _eps_f32(eps))
    return res, out, rstd


def _bwd_blocks(m: int, n: int, dtype, sm: int) -> int:
    """Choose persistent backward CTA count to saturate SM occupancy on tall narrow shapes."""
    if m <= sm:
        return m
    # Narrow rows (e.g. n=256 fp32 -> 64 threads = 2 warps/CTA) under-occupy SMs
    # with only 1 CTA/SM; launch up to 4 CTAs/SM when there are enough rows.
    width = 16 if dtype in (tp.float16, tp.bfloat16) else 32
    est_threads = min(512, threads_for_row(n, width, budget=RESIDENT_BUDGET))
    ctas_per_sm = min(4, max(1, 256 // max(32, est_threads)))
    if ctas_per_sm > 1 and m >= sm * ctas_per_sm * 4:
        return sm * ctas_per_sm
    return sm


def rmsnorm_bwd(
    x: tp.Tensor, weight: tp.Tensor, dout: tp.Tensor, rstd: tp.Tensor,
    threads: int | None = None, blocks: int | None = None,
):
    """Gradients of :func:`rmsnorm_fwd` with respect to the input and the weight."""

    m, n = x.shape
    dtype = x.dtype
    w_dtype = weight.dtype
    sm = _sm_count if _sm_count is not None else _multiprocessors()
    eff_blocks = _bwd_blocks(m, n, dtype, sm) if blocks is None else blocks
    dev = x.device
    dx = _empty_strided((m, n), (n, 1), dtype=dtype, device=dev)
    dw_partial = _empty_strided((eff_blocks, n), (n, 1), dtype=tp.float32, device=dev)
    dw = _empty_strided((n,), (1,), dtype=w_dtype, device=dev)
    if threads is None and blocks is None:
        entry = _bwd_fast.get((n, dtype, eff_blocks, w_dtype))
        if entry is not None and entry[0] in _bwd_cache:
            _, fn, w_cute = entry
            fn(x, weight, dout, rstd, dx, dw_partial)
            column_sum(dw_partial, dw, eff_blocks, n, w_cute, w_dtype)
            return dx, dw
    cutlass_dtype = DTYPE_MAP[dtype]
    vec = vector_length(n, cutlass_dtype.width)
    eff_threads = threads
    if eff_threads is None:
        eff_threads = min(512, threads_for_row(n, cutlass_dtype.width, budget=RESIDENT_BUDGET))
    plan = RmsNormBwd(cutlass_dtype, n, eff_threads, vec, eff_blocks)

    def build():
        return cute.compile(
            plan,
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_dtype, (n,), vec),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (cute.sym_int(),), 1),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (eff_blocks, n), vec),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    cache_key = (n, dtype, eff_threads, vec, eff_blocks, plan.stage, plan.hold)
    fn = compile_cached(_bwd_cache, cache_key, build)
    w_cute = DTYPE_MAP[w_dtype]
    if threads is None and blocks is None:
        _bwd_fast[(n, dtype, eff_blocks, w_dtype)] = (cache_key, fn, w_cute)
    fn(x, weight, dout, rstd, dx, dw_partial)
    column_sum(dw_partial, dw, eff_blocks, n, w_cute, w_dtype)
    return dx, dw


def add_rmsnorm_bwd(
    x: tp.Tensor, weight: tp.Tensor, dout: tp.Tensor, dres: tp.Tensor, rstd: tp.Tensor,
    threads: int | None = None, blocks: int | None = None,
):
    """Fused ``(rmsnorm_bwd_dx + dres, rmsnorm_bwd_dw)`` in a single pass."""

    m, n = x.shape
    dtype = x.dtype
    w_dtype = weight.dtype
    sm = _sm_count if _sm_count is not None else _multiprocessors()
    eff_blocks = _bwd_blocks(m, n, dtype, sm) if blocks is None else blocks
    dev = x.device
    dx = _empty_strided((m, n), (n, 1), dtype=dtype, device=dev)
    dw_partial = _empty_strided((eff_blocks, n), (n, 1), dtype=tp.float32, device=dev)
    dw = _empty_strided((n,), (1,), dtype=w_dtype, device=dev)
    if threads is None and blocks is None:
        entry = _add_bwd_fast.get((n, dtype, eff_blocks, w_dtype))
        if entry is not None and entry[0] in _add_bwd_cache:
            _, fn, w_cute = entry
            fn(x, weight, dout, dres, rstd, dx, dw_partial)
            column_sum(dw_partial, dw, eff_blocks, n, w_cute, w_dtype)
            return dx, dw
    cutlass_dtype = DTYPE_MAP[dtype]
    vec = vector_length(n, cutlass_dtype.width)
    eff_threads = threads
    if eff_threads is None:
        eff_threads = min(512, threads_for_row(n, cutlass_dtype.width, budget=RESIDENT_BUDGET))
    plan = AddRmsNormBwd(cutlass_dtype, n, eff_threads, vec, eff_blocks)

    def build():
        return cute.compile(
            plan,
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_dtype, (n,), vec),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (cute.sym_int(),), 1),
            fake_tensor(cutlass_dtype, (cute.sym_int(), n), vec),
            fake_tensor(Float32, (eff_blocks, n), vec),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    cache_key = (n, dtype, eff_threads, vec, eff_blocks, plan.stage, plan.hold)
    fn = compile_cached(_add_bwd_cache, cache_key, build)
    w_cute = DTYPE_MAP[w_dtype]
    if threads is None and blocks is None:
        _add_bwd_fast[(n, dtype, eff_blocks, w_dtype)] = (cache_key, fn, w_cute)
    fn(x, weight, dout, dres, rstd, dx, dw_partial)
    column_sum(dw_partial, dw, eff_blocks, n, w_cute, w_dtype)
    return dx, dw
