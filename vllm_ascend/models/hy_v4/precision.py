# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rounding boundaries shared by HY4's CUDA reference and Ascend modules."""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.utils.torch_utils import direct_register_custom_op


def _silu_and_mul(x: torch.Tensor, clamp_limit: float) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    if clamp_limit > 0:
        gate = gate.clamp(max=clamp_limit)
        up = up.clamp(min=-clamp_limit, max=clamp_limit)
    # CUDA's scalar_t SiLU result is rounded before the multiplication.
    # npu_swiglu keeps a wider intermediate and changes the subsequent FP8
    # rounding, even when the incoming gate/up tensors are bitwise equal.
    return F.silu(gate) * up


def _silu_and_mul_fake(x: torch.Tensor, clamp_limit: float) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


def _mxfp8_silu_and_mul(x: torch.Tensor, clamp_limit: float) -> torch.Tensor:
    """Keep FP32 activation values until the final MXFP8 conversion.

    Humming's quantized input processor applies the activation in FP32 and
    converts directly to FP8. A BF16 intermediate changes rounding and can
    also change the block maximum used to choose an E8M0 scale.
    """
    gate, up = x.float().chunk(2, dim=-1)
    if clamp_limit > 0:
        gate = gate.clamp(max=clamp_limit)
        up = up.clamp(min=-clamp_limit, max=clamp_limit)
    return gate / (1.0 + torch.exp(-gate)) * up


def _mxfp8_silu_and_mul_fake(x: torch.Tensor, clamp_limit: float) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2), dtype=torch.float32)


direct_register_custom_op(
    op_name="hy4_silu_and_mul",
    op_func=_silu_and_mul,
    fake_impl=_silu_and_mul_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="hy4_mxfp8_silu_and_mul",
    op_func=_mxfp8_silu_and_mul,
    fake_impl=_mxfp8_silu_and_mul_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def silu_and_mul(x: torch.Tensor, clamp_limit: float = 0.0) -> torch.Tensor:
    return torch.ops.vllm.hy4_silu_and_mul(x, clamp_limit)


def mxfp8_silu_and_mul(x: torch.Tensor, clamp_limit: float = 0.0) -> torch.Tensor:
    return torch.ops.vllm.hy4_mxfp8_silu_and_mul(x, clamp_limit)


class HYV4SiluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(x)
