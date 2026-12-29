"""Tests for Layer 0 gated delta rule functional and native primitives."""

import unittest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.nn._gdn_functional import l2norm


def _manual_delta_rule(q, k, v, g, beta, l2norm_qk=False):
    """Plain per-token loop over the delta rule; q/k/v [B,T,H,D].

    ``g`` is either [B,T,H] (per head) or [B,T,H,dk] (per channel); the loop
    broadcasts it against the state automatically.
    """
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    q = q.to(tp.float32)
    k = k.to(tp.float32)
    v = v.to(tp.float32)
    if l2norm_qk:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)
    q = q * dk**-0.5
    state = tp.zeros(B, H, dk, dv, dtype=tp.float32)
    outs = []
    for t in range(T):
        exp_g = g[:, t].exp()
        # [B,H] per-head decay needs two trailing axes, [B,H,dk] per-channel
        # decay only one, to broadcast against the [B,H,dk,dv] state.
        exp_g = exp_g[..., None, None] if exp_g.dim() == 2 else exp_g[..., None]
        state = state * exp_g
        kv_mem = (state * k[:, t].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, t].to(tp.float32) - kv_mem) * beta[:, t].unsqueeze(-1)
        state = state + k[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((state * q[:, t].unsqueeze(-1)).sum(dim=-2).unsqueeze(1))
    return tp.cat(outs, dim=1), state


class TestGatedDeltaRule(unittest.TestCase):
    def _inputs(self, seed=0, B=2, T=37, H=3, DK=12, DV=8):
        tp.manual_seed(seed)
        q = tp.randn(B, T, H, DK)
        k = tp.randn(B, T, H, DK)
        v = tp.randn(B, T, H, DV)
        g = -tp.rand(B, T, H).abs() * 0.3 - 0.01
        beta = tp.rand(B, T, H)
        return q, k, v, g, beta

    def test_chunk_matches_recurrent(self):
        q, k, v, g, beta = self._inputs()
        for chunk_size in (64, 16, 8):  # single chunk, padded, multi-chunk
            out_c, state_c = F.chunk_gated_delta_rule(
                q, k, v, g, beta, chunk_size=chunk_size,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            out_r, state_r = F.recurrent_gated_delta_rule(
                q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            self.assertLess((out_c - out_r).abs().max().item(), 1e-5)
            self.assertLess((state_c - state_r).abs().max().item(), 1e-5)

    def test_matches_manual_loop(self):
        q, k, v, g, beta = self._inputs(seed=1, T=7)
        out_c, state_c = F.chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=4, output_final_state=True,
        )
        out_m, state_m = _manual_delta_rule(q, k, v, g, beta)
        self.assertLess((out_c - out_m).abs().max().item(), 1e-4)
        self.assertLess((state_c - state_m).abs().max().item(), 1e-4)

    def test_recurrent_matches_manual_with_l2norm(self):
        q, k, v, g, beta = self._inputs(seed=2, T=5)
        out_r, _ = F.recurrent_gated_delta_rule(
            q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        out_m, _ = _manual_delta_rule(q, k, v, g, beta, l2norm_qk=True)
        self.assertLess((out_r - out_m).abs().max().item(), 1e-4)

    def test_initial_state_continues_the_sequence(self):
        """Seeding the state with the first chunk's result reproduces a single
        pass over the concatenated sequence."""
        q, k, v, g, beta = self._inputs(seed=3, T=12)
        half = 6
        _, state = F.chunk_gated_delta_rule(
            q[:, :half], k[:, :half], v[:, :half], g[:, :half], beta[:, :half],
            chunk_size=4, output_final_state=True,
        )
        tail_out, tail_state = F.chunk_gated_delta_rule(
            q[:, half:], k[:, half:], v[:, half:], g[:, half:], beta[:, half:],
            chunk_size=4, initial_state=state, output_final_state=True,
        )
        full_out, full_state = F.chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=4, output_final_state=True,
        )
        self.assertLess((tail_out - full_out[:, half:]).abs().max().item(), 1e-4)
        self.assertLess((tail_state - full_state).abs().max().item(), 1e-4)

    def test_ops_mega_gated_delta_rule(self):
        q, k, v, g, beta = self._inputs(seed=4, T=10)
        out_m, st_m = tp.ops.mega.gated_delta_rule(
            q, k, v, g, beta, chunk_size=4, output_final_state=True
        )
        out_f, st_f = F.chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=4, output_final_state=True
        )
        self.assertLess((out_m - out_f).abs().max().item(), 1e-6)
        self.assertLess((st_m - st_f).abs().max().item(), 1e-6)


class TestKimiDeltaRule(unittest.TestCase):
    def _inputs(self, seed=0, B=2, T=37, H=3, DK=12, DV=6):
        tp.manual_seed(seed)
        q = tp.randn(B, T, H, DK)
        k = tp.randn(B, T, H, DK)
        v = tp.randn(B, T, H, DV)
        g = -tp.rand(B, T, H, DK).abs() * 0.3 - 0.01  # per channel
        beta = tp.rand(B, T, H)
        return q, k, v, g, beta

    def test_chunk_matches_recurrent(self):
        q, k, v, g, beta = self._inputs()
        for chunk_size in (64, 16, 8):
            out_c, state_c = F.chunk_kimi_delta_rule(
                q, k, v, g, beta, chunk_size=chunk_size,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            out_r, state_r = F.recurrent_kimi_delta_rule(
                q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            self.assertLess((out_c - out_r).abs().max().item(), 1e-5)
            self.assertLess((state_c - state_r).abs().max().item(), 1e-5)

    def test_matches_manual_loop(self):
        q, k, v, g, beta = self._inputs(seed=1, T=7)
        out_c, state_c = F.chunk_kimi_delta_rule(
            q, k, v, g, beta, chunk_size=4, output_final_state=True,
        )
        out_m, state_m = _manual_delta_rule(q, k, v, g, beta)
        self.assertLess((out_c - out_m).abs().max().item(), 1e-4)
        self.assertLess((state_c - state_m).abs().max().item(), 1e-4)


class TestNativeGdnAndMmPlusMmMeta(unittest.TestCase):
    def test_gdn_meta_shapes_and_dtypes(self):
        g = tp.empty((2, 4, 3, 16), dtype=tp.float32, device="meta")
        decay = tp.ops.tp._gdn_chunk_decay(g)
        self.assertEqual(decay.shape, tp.Size((2, 4, 3, 16, 16)))
        self.assertEqual(decay.dtype, tp.float32)

        grad_g = tp.ops.tp._gdn_chunk_decay_backward(decay, decay, g)
        self.assertEqual(grad_g.shape, g.shape)

        inv = tp.ops.tp._gdn_unit_lower_tri_inv(decay)
        self.assertEqual(inv.shape, decay.shape)
        grad_l = tp.ops.tp._gdn_unit_lower_tri_inv_backward(inv, inv)
        self.assertEqual(grad_l.shape, decay.shape)

        bh, nc, c, dk, dv = 8, 3, 16, 12, 10
        val = tp.empty((bh, nc, c, dv), dtype=tp.bfloat16, device="meta")
        kc = tp.empty((bh, nc, c, dk), dtype=tp.bfloat16, device="meta")
        qs = tp.empty((bh, nc, c, dk), dtype=tp.bfloat16, device="meta")
        att = tp.empty((bh, nc, c, c), dtype=tp.bfloat16, device="meta")
        le = tp.empty((bh, nc), dtype=tp.float32, device="meta")
        kd = tp.empty((bh, nc, dk, c), dtype=tp.bfloat16, device="meta")
        st0 = tp.empty((bh, dk, dv), dtype=tp.float32, device="meta")

        out, final_st, hist, v_new = tp.ops.tp._gdn_chunk_scan(
            val, kc, qs, att, le, kd, st0
        )
        self.assertEqual(out.shape, tp.Size((bh, nc, c, dv)))
        self.assertEqual(out.dtype, tp.bfloat16)
        self.assertEqual(final_st.shape, tp.Size((bh, dk, dv)))
        self.assertEqual(final_st.dtype, tp.float32)
        self.assertEqual(hist.shape, tp.Size((nc + 1, bh, dk, dv)))
        self.assertEqual(hist.dtype, tp.float32)
        self.assertEqual(v_new.shape, tp.Size((bh, nc, c, dv)))
        self.assertEqual(v_new.dtype, tp.bfloat16)

        grads = tp.ops.tp._gdn_chunk_scan_backward(
            out, final_st, kc, qs, att, le, kd, hist, v_new
        )
        self.assertEqual(len(grads), 7)
        self.assertEqual(grads[0].shape, val.shape)
        self.assertEqual(grads[1].shape, kc.shape)
        self.assertEqual(grads[2].shape, qs.shape)
        self.assertEqual(grads[3].shape, att.shape)
        self.assertEqual(grads[4].shape, le.shape)
        self.assertEqual(grads[5].shape, kd.shape)
        self.assertEqual(grads[6].shape, st0.shape)
        self.assertEqual(grads[6].dtype, tp.float32)

    def test_native_mm_plus_mm_cpu_and_meta(self):
        tp.manual_seed(0)
        a = tp.randn(4, 6, requires_grad=True)
        b = tp.randn(6, 5, requires_grad=True)
        c = tp.randn(4, 3, requires_grad=True)
        d = tp.randn(3, 5, requires_grad=True)

        y = tp.ops.tp._mm_plus_mm(a, b, c, d)
        ref = tp.mm(a, b) + tp.mm(c, d)
        self.assertTrue(tp.allclose(y, ref, atol=1e-5, rtol=1e-5))

        out = tp.empty(4, 5)
        tp.ops.tp._mm_plus_mm.out(a.detach(), b.detach(), c.detach(), d.detach(), out=out)
        self.assertTrue(tp.allclose(out, ref.detach(), atol=1e-5, rtol=1e-5))

        y.pow(2).sum().backward()
        ga, gb, gc, gd = a.grad.clone(), b.grad.clone(), c.grad.clone(), d.grad.clone()
        for t in (a, b, c, d):
            t.grad = None
        (tp.mm(a, b) + tp.mm(c, d)).pow(2).sum().backward()
        self.assertTrue(tp.allclose(ga, a.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(tp.allclose(gb, b.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(tp.allclose(gc, c.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(tp.allclose(gd, d.grad, atol=1e-5, rtol=1e-5))

        am = tp.empty((4, 6), device="meta")
        bm = tp.empty((6, 5), device="meta")
        cm = tp.empty((4, 3), device="meta")
        dm = tp.empty((3, 5), device="meta")
        ym = tp.ops.tp._mm_plus_mm(am, bm, cm, dm)
        self.assertEqual(ym.shape, tp.Size((4, 5)))
        self.assertEqual(ym.dtype, tp.float32)


if __name__ == "__main__":
    unittest.main()
