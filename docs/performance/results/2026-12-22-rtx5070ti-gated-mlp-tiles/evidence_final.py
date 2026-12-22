"""归档级配对证据：3 shapes × {default128x128, new128x64, ref}，8 轮交替，JSONL 输出"""
import time, sys, statistics, json
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/shane/github/holtwood-system/trifuse")
from trifuse.kernels.gated_mlp import fused_gated_mlp

def measure(f, iters):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000

out = open("/tmp/trifuse-tune/paired-evidence.jsonl", "w")
meta = {
    "gpu": torch.cuda.get_device_name(0),
    "cc": torch.cuda.get_device_capability(0),
    "torch": torch.__version__,
    "triton": __import__("triton").__version__,
    "driver": torch.version.cuda,
}
print(json.dumps({"meta": meta}), flush=True)
out.write(json.dumps({"meta": meta}) + "\n")

for (B, S, H, I, label, iters) in [
    (8, 2048, 4096, 11008, "bench-llama7b-like", 15),
    (4, 512, 1024, 2816, "example-demo", 40),
    (1, 1, 4096, 11008, "decode-m1", 40),
]:
    x = torch.randn(B, S, H, device="cuda", dtype=torch.float16)
    gw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1
    uw = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.1
    variants = {
        "default_128x128": lambda: fused_gated_mlp(x, gw, uw, activation="silu"),
        "new_128x64": lambda: fused_gated_mlp(x, gw, uw, activation="silu", BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, num_warps=8, num_stages=3),
    }
    if label == "bench-llama7b-like":
        variants["unfused_ref"] = lambda: F.silu(F.linear(x, gw)) * F.linear(x, uw)
    for f in variants.values():
        for _ in range(6):
            f()
    torch.cuda.synchronize()
    rows = []
    for r in range(8):
        row = {n: measure(f, iters) for n, f in variants.items()}
        rows.append(row)
    rec = {"shape": label, "B": B, "S": S, "H": H, "I": I, "rounds": rows}
    out.write(json.dumps(rec) + "\n")
    d = statistics.median([r["default_128x128"] for r in rows])
    n = statistics.median([r["new_128x64"] for r in rows])
    paired = [r["default_128x128"] / r["new_128x64"] for r in rows]
    line = f"{label}: default {d:.3f}ms  new128x64 {n:.3f}ms  paired-ratio median {statistics.median(paired):.3f}x min {min(paired):.3f} max {max(paired):.3f}"
    if "unfused_ref" in rows[0]:
        rf = statistics.median([r["unfused_ref"] for r in rows])
        pr = [r["unfused_ref"] / r["new_128x64"] for r in rows]
        pd = [r["unfused_ref"] / r["default_128x128"] for r in rows]
        line += f"\n  unfused_ref {rf:.3f}ms | new vs ref paired median {statistics.median(pr):.3f}x | default vs ref median {statistics.median(pd):.3f}x"
    print(line, flush=True)
out.close()
print("evidence written to /tmp/trifuse-tune/paired-evidence.jsonl", flush=True)
