# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""HY4 external attention sink and elementwise output-gate kernels.

Keep the BF16 sigmoid/factor rounding before multiplication; removing it is
not equivalent to the current PyTorch operator chain.
"""

import torch
from vllm.triton_utils import tl, triton

_ELEMENTS_PER_PROGRAM = 512


@triton.jit
def _sink_fused_kernel(X, MAX, SUM, SINK, Y, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    row = i // D
    den = tl.load(SUM + row, valid, 0).to(tl.float32)
    maximum = tl.load(MAX + row, valid, 0).to(tl.float32)
    sink = tl.load(SINK + row % H, valid, 0).to(tl.float32)
    # The constant is torch.finfo(torch.float32).tiny.
    lse = maximum + tl.log(tl.maximum(den, 1.1754943508222875e-38))
    factor = (1.0 / (1.0 + tl.exp(-(lse - sink)))).to(X.dtype.element_ty)
    x = tl.load(X + i, valid, 0).to(tl.float32)
    result = x * factor.to(tl.float32)
    tl.store(Y + i, tl.where(den > 0, result, 0), valid)


@triton.jit
def _gate_fused_kernel(X, G, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    gate = tl.load(G + i, mask, 0).to(tl.float32)
    factor = (1.0 / (1.0 + tl.exp(-gate))).to(G.dtype.element_ty)
    x = tl.load(X + i, mask, 0).to(tl.float32)
    tl.store(Y + i, x * factor.to(tl.float32), mask)


def supported_sink(x: torch.Tensor, maximum: torch.Tensor, denominator: torch.Tensor, sink: torch.Tensor) -> bool:
    """Check layout without copying tensors or synchronizing the device."""
    return (
        x.device.type == "npu"
        and x.ndim == 3
        and x.is_contiguous()
        and x.dtype in (torch.float32, torch.bfloat16)
        and maximum.numel() == denominator.numel() == x.shape[0] * x.shape[1]
        and sink.numel() == x.shape[1]
        and all(
            t.device == x.device and t.dtype == torch.float32 and t.is_contiguous()
            for t in (maximum, denominator, sink)
        )
    )


def sink_fused(x: torch.Tensor, maximum: torch.Tensor, denominator: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Apply the sink chain; empty rows are zero even if x is unwritten/NaN."""
    if not supported_sink(x, maximum, denominator, sink):
        raise ValueError("unsupported sink layout, dtype or device")
    y = torch.empty_like(x)
    if x.numel():
        _sink_fused_kernel[(triton.cdiv(x.numel(), _ELEMENTS_PER_PROGRAM),)](
            x,
            maximum,
            denominator,
            sink,
            y,
            x.numel(),
            x.shape[1],
            x.shape[2],
            _ELEMENTS_PER_PROGRAM,
            enable_fp_fusion=False,
        )
    return y


def gate_fused_(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Preserve the current in-place output contract, elementwise gates only."""
    if not (
        x.device.type == "npu"
        and x.device == gate.device
        and x.shape == gate.shape
        and x.dtype == gate.dtype
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and gate.is_contiguous()
    ):
        raise ValueError("unsupported gate layout, dtype or device")
    if x.numel():
        _gate_fused_kernel[(triton.cdiv(x.numel(), _ELEMENTS_PER_PROGRAM),)](
            x, gate, x, x.numel(), _ELEMENTS_PER_PROGRAM, enable_fp_fusion=False
        )
    return x
