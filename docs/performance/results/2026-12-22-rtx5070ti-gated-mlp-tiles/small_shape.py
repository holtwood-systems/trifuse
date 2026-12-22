"""小形状 dispatch 影响面配对测量（example demo 形状 + 更小）"""
import time, sys, statistics
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/shane/github/holtwood-system/trifuse")
from trifuse.kernels.gated_mlp import fused_gated_mlp

def measure(f, iters=30):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000

for (B, S, H, I, label) in [
    (4, 512, 1024, 2816, "example demo"),
    (2, 32, 512, 1024, "test-scale tiny"),
    (1, 1, 4096, 11008, "decode-like M=1"),
]:
    x = torch.randn(B, S, H, device="cuda", dtype=torch.float16)
    gw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1
    uw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1
    variants = {
        "default": lambda: fused_gated_mlp(x, gw, uw, activation="silu"),
        "tuned256": lambda: fused_gated_mlp(x, gw, uw, activation="silu", BLOCK_M=256, BLOCK_N=64, BLOCK_K=64, num_warps=8, num_stages=3),
        "tuned128n64": lambda: fused_gated_mlp(x, gw, uw, activation="silu", BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, num_warps=8, num_stages=3),
    }
    for f in variants.values():
        for _ in range(5):
            f()
    torch.cuda.synchronize()
    ratios = []
    raw = []
    for r in range(8):
        row = {n: measure(f) for n, f in variants.items()}
        ratios.append((row["default"]/row["tuned256"], row["default"]/row["tuned128n64"]))
        raw.append(row)
    r256 = statistics.median([a for a, b in ratios])
    r128 = statistics.median([b for a, b in ratios])
    base = statistics.median([row["default"] for row in raw])
    print(f"{label} B{B} S{S} H{H} I{I}: default {base*1000:.1f}us | tuned256 相对 default {r256:.3f}x | tuned128n64 {r128:.3f}x", flush=True)
