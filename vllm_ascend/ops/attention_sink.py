# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch


def apply_attention_sink(
    output: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Add a per-head zero-value sink to an already normalized TND output."""
    num_tokens, num_heads = output.shape[:2]
    maximum = softmax_max.float().reshape(num_tokens, num_heads)
    denominator = softmax_sum.float().reshape(num_tokens, num_heads)
    valid = denominator > 0
    logsumexp = maximum + denominator.clamp_min(torch.finfo(torch.float32).tiny).log()
    factor = torch.sigmoid(logsumexp - sink.float().view(1, num_heads))
    # Empty/padded rows can contain unwritten output or -inf maxima.
    return torch.where(valid.unsqueeze(-1), output * factor.unsqueeze(-1).to(output.dtype), 0)
