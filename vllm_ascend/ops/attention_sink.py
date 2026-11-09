# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
from vllm import envs
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

if HAS_TRITON:
    from vllm_ascend.ops.triton.hy4_attention_fusion import gate_fused_, sink_fused, supported_sink

# Restrict dispatch to shapes with measured gains on the A5 profile. In
# particular, sink fusion regresses at T=257 even though gate fusion improves.
_HY4_SINK_SHAPE = (32, 8, 512)
_HY4_GATE_SHAPES = ((32, 2048), (257, 2048))


def apply_attention_sink(
    output: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Include a per-head zero-value sink in normalized TND attention."""
    if (
        HAS_TRITON
        and not envs.VLLM_BATCH_INVARIANT
        and tuple(output.shape) == _HY4_SINK_SHAPE
        and output.dtype == torch.bfloat16
        and supported_sink(output, softmax_max, softmax_sum, sink)
        and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    ):
        return sink_fused(output, softmax_max, softmax_sum, sink)
    num_tokens, num_heads = output.shape[:2]
    maximum = softmax_max.float().reshape(num_tokens, num_heads)
    denominator = softmax_sum.float().reshape(num_tokens, num_heads)
    logsumexp = maximum + denominator.clamp_min(torch.finfo(torch.float32).tiny).log()
    factor = torch.sigmoid(logsumexp - sink.float().view(1, num_heads))
    return torch.where((denominator > 0).unsqueeze(-1), output * factor.unsqueeze(-1).to(output.dtype), 0)


def apply_hy4_output_gate_(output: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Apply elementwise sigmoid gating, preserving output storage and rounding."""
    if (
        HAS_TRITON
        and not envs.VLLM_BATCH_INVARIANT
        and tuple(output.shape) in _HY4_GATE_SHAPES
        and output.device.type == "npu"
        and output.device == gates.device
        and output.dtype == gates.dtype == torch.bfloat16
        and output.shape == gates.shape
        and output.is_contiguous()
        and gates.is_contiguous()
        and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    ):
        return gate_fused_(output, gates)
    return output.mul_(torch.sigmoid(gates))
