"""Data-decided extents through Stax: a top-1 mixture-of-experts layer.

Routing sends each token to one expert, so how many tokens each expert sees
is decided by the data on every call.  Before unbacked-extent support the
whole region fell back to the graph executor; now the expert gathers,
matmuls, activations and scatters are compiled with each expert's token
count carried as a symbol read at run time.

Usage::

    python benchmark/bench_unbacked_moe.py [--device cuda] [--tokens 4096]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


class TopOneMoE(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int) -> None:
        super().__init__()
        self.router = nn.Linear(dim, experts, bias=False)
        self.up = nn.Parameter(tp.randn(experts, dim, hidden) / dim ** 0.5)
        self.down = nn.Parameter(tp.randn(experts, hidden, dim) / hidden ** 0.5)
        self.experts = experts

    def forward(self, x):
        logits = self.router(x)
        gate, choice = F.softmax(logits, dim=-1).max(dim=-1)
        out = tp.zeros_like(x)
        for e in range(self.experts):
            idx = (choice == e).nonzero().squeeze(-1)
            tokens = x.index_select(0, idx)
            y = F.gelu(tokens @ self.up[e]) @ self.down[e]
            y = y * gate.index_select(0, idx).unsqueeze(-1)
            out = out.index_add(0, idx, y)
        return out + x


def _sync(device: str) -> None:
    if device == "cuda":
        tp.cuda.synchronize()


def _time(fn, device: str, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if tp.cuda.is_available() else "cpu")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    device = args.device
    tp.manual_seed(0)
    model = TopOneMoE(args.dim, args.hidden, args.experts).to(device)
    batches = [tp.randn(args.tokens, args.dim, device=device) for _ in range(4)]

    results: dict = {"config": vars(args)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = tp.compile(model, backend="stax")
        # Inference: different batches route differently, so every call has
        # different per-expert counts.
        with tp.no_grad():
            worst = 0.0
            for batch in batches:
                ref = model(batch)
                got = compiled(batch)
                worst = max(worst, ((got - ref).abs().max() / ref.abs().max()).item())
            results["inference_max_rel_err"] = worst
            counter = iter(range(10**9))

            def eager_step():
                model(batches[next(counter) % len(batches)])

            def compiled_step():
                compiled(batches[next(counter) % len(batches)])

            results["inference_eager_ms"] = _time(eager_step, device, args.iters, 3)
            results["inference_compiled_ms"] = _time(compiled_step, device, args.iters, 3)

        # Training: forward + backward through the routed experts.
        compiled_train = tp.compile(model, backend="stax")
        params = list(model.parameters())

        def grads(fn, batch):
            for p in params:
                p.grad = None
            fn(batch).square().mean().backward()
            return [p.grad.clone() for p in params]

        worst = 0.0
        for batch in batches:
            ref = grads(model, batch)
            got = grads(compiled_train, batch)
            for a, b in zip(got, ref):
                worst = max(worst, ((a - b).abs().max() / (b.abs().max() + 1e-12)).item())
        results["training_grad_max_rel_err"] = worst

        def eager_train():
            model(batches[next(counter) % len(batches)]).square().mean().backward()

        def compiled_train_step():
            compiled_train(batches[next(counter) % len(batches)]).square().mean().backward()

        results["training_eager_ms"] = _time(eager_train, device, args.iters, 3)
        results["training_compiled_ms"] = _time(compiled_train_step, device, args.iters, 3)
    results["fallback_warnings"] = sorted(
        {str(w.message).splitlines()[0][:160] for w in caught
         if "fall" in str(w.message) or "eager" in str(w.message) or "captured" in str(w.message)}
    )
    results["inference_speedup"] = results["inference_eager_ms"] / results["inference_compiled_ms"]
    results["training_speedup"] = results["training_eager_ms"] / results["training_compiled_ms"]
    print(json.dumps(results, indent=2))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
