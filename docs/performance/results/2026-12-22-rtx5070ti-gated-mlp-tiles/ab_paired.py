"""配对比率法：每轮内 back-to-back 测量，比率对时钟状态不变"""
import time, sys, statistics
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/shane/github/holtwood-system/trifuse")
from trifuse.kernels.gated_mlp import fused_gated_mlp

B, S, H, I = 8, 2048, 4096, 11008
x = torch.randn(B, S, H, device="cuda", dtype=torch.float16)
gw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1
uw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1

def ref():
    return F.silu(F.linear(x, gw)) * F.linear(x, uw)
def fused_default():
    return fused_gated_mlp(x, gw, uw, activation="silu")
def fused_tuned():
    return fused_gated_mlp(x, gw, uw, activation="silu",
                           BLOCK_M=256, BLOCK_N=64, BLOCK_K=64, num_warps=8, num_stages=3)

variants = [("ref", ref), ("default", fused_default), ("tuned256", fused_tuned)]
for _, f in variants:
    for _ in range(5):
        f()
torch.cuda.synchronize()

def measure(f, iters=15):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000

ROUNDS = 10
rows = []
for r in range(ROUNDS):
    row = {}
    for name, f in variants:
        row[name] = measure(f)
    rows.append(row)
    print(f"r{r}: ref {row['ref']:.2f}  default {row['default']:.2f}  tuned {row['tuned256']:.2f}  "
          f"| ratios: tuned/default {row['default']/row['tuned256']:.3f}  ref/tuned {row['ref']/row['tuned256']:.3f}", flush=True)

r_td = [row['default']/row['tuned256'] for row in rows]
r_rt = [row['ref']/row['tuned256'] for row in rows]
r_rd = [row['ref']/row['default'] for row in rows]
print(f"\ntuned256 相对 default 提速比:  median {statistics.median(r_td):.3f}x  min {min(r_td):.3f}  max {max(r_td):.3f}")
print(f"tuned256 相对 ref 加速比:      median {statistics.median(r_rt):.3f}x  min {min(r_rt):.3f}  max {max(r_rt):.3f}")
print(f"default 相对 ref（原口径）:     median {statistics.median(r_rd):.3f}x")
