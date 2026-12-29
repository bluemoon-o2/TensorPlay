import os
import subprocess
import sys


def test_native_parallel_pool_stress():
    """Stress the native intraop thread pool completion handshake across
    thousands of rapid multi-task dispatches to ensure there is no stack
    use-after-free or missed wakeup when spinning transitions to parking."""
    script = """
import tensorplay as tp

tp.set_num_threads(4)
x = tp.randn(256, 512)
for _ in range(2000):
    y = x.exp()
    z = (y + x).sum()
assert float(z.item()) == float(z.item())

# Exercise sizes spanning fast spin completions and longer condvar-parked loops.
for rows in (64, 256, 1024, 4096):
    a = tp.randn(rows, 512)
    b = tp.randn(rows, 512)
    for _ in range(50):
        c = (a.sin() + b.cos()).sum()
        assert float(c.item()) == float(c.item())
"""
    env = os.environ.copy()
    env["TP_PARALLEL_BACKEND"] = "native"
    env["OMP_NUM_THREADS"] = "4"
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"native parallel pool stress failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
