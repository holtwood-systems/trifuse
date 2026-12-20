"""Auto-tuning framework for Triton kernels.

experimental：未接入 kernel dispatch，不在包根公共面导出；按需从
``trifuse.autotuner`` 显式导入使用。接口随时可能变化。
"""

from trifuse.autotuner.cache import ConfigCache
from trifuse.autotuner.configs import (
    GATED_MLP_CONFIGS,
    RMSNORM_ROPE_CONFIGS,
)
from trifuse.autotuner.tuner import TritonAutoTuner

__all__ = [
    "TritonAutoTuner",
    "RMSNORM_ROPE_CONFIGS",
    "GATED_MLP_CONFIGS",
    "ConfigCache",
]
