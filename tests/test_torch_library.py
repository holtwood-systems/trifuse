"""torch.library 自定义算子注册测试。

Feature: triton-fused-operators
Validates: `import trifuse` 后 `torch.ops.trifuse.*` 可调用，
与 kernel 直接调用/torch.mm 差分一致，CPU 输入被拒绝，torch.compile smoke。
"""

import pytest
import torch

# Skip all tests if CUDA is not available
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def _has_inductor_template_conflict():
    """识别 Inductor 初始化阶段的模板重复注册冲突。

    该冲突不是上游缺陷：干净 torch 安装不会同时存在 legacy
    `torch/_inductor/kernel/flex_attention.py` 与新布局 `flex/` 包；
    两者并存是旧版本 torch 卸载不完整的残留（可用 wheel RECORD 核对）。
    """
    try:
        import torch._inductor.compile_fx  # noqa: F401
    except AssertionError as exc:
        return str(exc) == "duplicate template name"
    return False


def test_sgemm_op_matches_torch_mm():
    """torch.ops.trifuse.sgemm 应与 torch.mm 差分一致。"""
    import trifuse  # noqa: F401  # 触发 torch.ops.trifuse.* 注册

    torch.manual_seed(0)
    a = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    b = torch.randn(256, 64, device="cuda", dtype=torch.float16)

    out = torch.ops.trifuse.sgemm(a, b)
    ref = a @ b

    assert out.shape == (128, 64)
    assert torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


def test_rmsnorm_rope_op_matches_kernel():
    """torch.ops.trifuse.fused_rmsnorm_rope 应与 kernel 直接调用逐元素一致。"""
    import trifuse  # noqa: F401
    from trifuse.kernels.rmsnorm_rope import fused_rmsnorm_rope

    torch.manual_seed(1)
    batch, seq, hidden, head_dim = 2, 16, 128, 64
    x = torch.randn(batch, seq, hidden, device="cuda", dtype=torch.float16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.float16)
    cos = torch.randn(seq, head_dim, device="cuda", dtype=torch.float16)
    sin = torch.randn(seq, head_dim, device="cuda", dtype=torch.float16)

    out = torch.ops.trifuse.fused_rmsnorm_rope(x, weight, cos, sin)
    ref = fused_rmsnorm_rope(x, weight, cos, sin)

    assert out.shape == x.shape
    assert torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


def test_gated_mlp_op_matches_kernel():
    """torch.ops.trifuse.fused_gated_mlp 应与 kernel 直接调用逐元素一致。"""
    import trifuse  # noqa: F401
    from trifuse.kernels.gated_mlp import fused_gated_mlp

    torch.manual_seed(2)
    batch, seq, hidden, inter = 1, 8, 256, 512
    x = torch.randn(batch, seq, hidden, device="cuda", dtype=torch.float16)
    gate_weight = torch.randn(inter, hidden, device="cuda", dtype=torch.float16) * 0.1
    up_weight = torch.randn(inter, hidden, device="cuda", dtype=torch.float16) * 0.1

    out = torch.ops.trifuse.fused_gated_mlp(x, gate_weight, up_weight, activation="silu")
    ref = fused_gated_mlp(x, gate_weight, up_weight, activation="silu")

    assert out.shape == (batch, seq, inter)
    assert torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


def test_ops_reject_cpu_tensors():
    """CPU 输入应被明确拒绝（NotImplementedError，信息写明）。"""
    import trifuse  # noqa: F401

    a = torch.randn(4, 4)
    b = torch.randn(4, 4)
    with pytest.raises(NotImplementedError, match="CUDA"):
        torch.ops.trifuse.sgemm(a, b)

    x = torch.randn(1, 2, 8)
    weight = torch.randn(8)
    cos = torch.randn(2, 8)
    sin = torch.randn(2, 8)
    with pytest.raises(NotImplementedError, match="CUDA"):
        torch.ops.trifuse.fused_rmsnorm_rope(x, weight, cos, sin)

    with pytest.raises(NotImplementedError, match="CUDA"):
        torch.ops.trifuse.fused_gated_mlp(x, weight, weight)


def test_torch_compile_smoke():
    """torch.compile 对三个公开 op 做 smoke：必须编译成功且结果正确。"""
    if _has_inductor_template_conflict():
        pytest.fail(
            "torch 安装损坏：Inductor flex_attention 模板重复注册，原因是旧版本 "
            "torch 卸载不完整残留 legacy torch/_inductor/kernel/flex_attention.py"
            "（干净 wheel 不含此文件，可对照明细 torch-*.dist-info/RECORD）。"
            "修复：删除不在当前 wheel RECORD 中的残留文件后重装或重装 torch。"
        )
    import trifuse  # noqa: F401
    from trifuse.reference import fused_rmsnorm_rope as ref_rmsnorm_rope
    from trifuse.reference import gated_mlp as ref_gated_mlp

    torch.manual_seed(3)

    @torch.compile
    def compiled_sgemm(a, b):
        return torch.ops.trifuse.sgemm(a, b)

    @torch.compile
    def compiled_rmsnorm_rope(x, weight, cos, sin):
        return torch.ops.trifuse.fused_rmsnorm_rope(x, weight, cos, sin)

    @torch.compile
    def compiled_gated_mlp(x, gate_w, up_w):
        return torch.ops.trifuse.fused_gated_mlp(x, gate_w, up_w, activation="silu")

    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    b = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    out = compiled_sgemm(a, b)
    assert torch.allclose(out.float(), (a @ b).float(), rtol=1e-2, atol=1e-2)

    batch, seq, hidden, head_dim = 1, 8, 128, 64
    x = torch.randn(batch, seq, hidden, device="cuda", dtype=torch.float16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.float16)
    cos = torch.randn(seq, head_dim, device="cuda", dtype=torch.float16)
    sin = torch.randn(seq, head_dim, device="cuda", dtype=torch.float16)
    out_rn = compiled_rmsnorm_rope(x, weight, cos, sin)
    ref_rn = ref_rmsnorm_rope(x, weight, cos, sin, backend="cuda")
    assert torch.allclose(out_rn.float(), ref_rn.float(), rtol=2e-2, atol=1e-2)

    inter = 256
    gw = torch.randn(inter, hidden, device="cuda", dtype=torch.float16) * 0.1
    uw = torch.randn(inter, hidden, device="cuda", dtype=torch.float16) * 0.1
    out_gm = compiled_gated_mlp(x, gw, uw)
    ref_gm = ref_gated_mlp(x, gw, uw, activation="silu", backend="cuda")
    assert out_gm.shape == (batch, seq, inter)
    assert torch.allclose(out_gm.float(), ref_gm.float(), rtol=1e-2, atol=1e-2)
