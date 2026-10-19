# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device-independent HYV4 layout and normalization operations."""

import torch
from torch import nn


def mla_rope_tables(rotary_emb: nn.Module, positions: torch.Tensor, dtype: torch.dtype):
    """Select text/MRoPE frequencies and expand them for NPU MLA operators.

    The NPU interleaved-RoPE operators consume duplicated half-width tables,
    whereas the upstream cache stores [cos_half, sin_half]. Keep the supplied
    T/H/W positions: scalar cache offsets cannot represent a visual token.
    """
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("HYV4 positions must have shape [tokens] or [3, tokens]")
    cache = rotary_emb.cos_sin_cache
    cos, sin = cache[positions.long()].chunk(2, dim=-1)
    if positions.ndim == 2:
        sections = getattr(rotary_emb, "mrope_section", None)
        if not sections or len(sections) != 3 or sum(sections) != cos.shape[-1]:
            raise ValueError("HYV4 MRoPE sections must partition the rotary frequency dimension")
        if getattr(rotary_emb, "mrope_interleaved", False):
            channels = torch.arange(cos.shape[-1], device=cos.device)
            height = (channels % 3 == 1) & (channels < sections[1] * 3)
            width = (channels % 3 == 2) & (channels < sections[2] * 3)
            cos = torch.where(width, cos[2], torch.where(height, cos[1], cos[0]))
            sin = torch.where(width, sin[2], torch.where(height, sin[1], sin[0]))
        else:
            cos = torch.cat([part[i] for i, part in enumerate(cos.split(sections, dim=-1))], dim=-1)
            sin = torch.cat([part[i] for i, part in enumerate(sin.split(sections, dim=-1))], dim=-1)
    return (
        cos.to(dtype).repeat(1, 2).unsqueeze(1).unsqueeze(2),
        sin.to(dtype).repeat(1, 2).unsqueeze(1).unsqueeze(2),
    )


def indexer_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    """Rotate the *last* dimensions in the checkpoint's interleaved layout."""
    if rope_dim == 0:
        return x
    if rope_dim % 2 or rope_dim > x.shape[-1]:
        raise ValueError("Indexer RoPE dimension must be even and no larger than head_dim")
    half = rope_dim // 2
    cos = cos.reshape(-1, rope_dim)[:, :half].unsqueeze(1).float()
    sin = sin.reshape(-1, rope_dim)[:, :half].unsqueeze(1).float()
    nope, pe = x.split([x.shape[-1] - rope_dim, rope_dim], dim=-1)
    pairs = pe.float().reshape(*pe.shape[:-1], half, 2)
    even, odd = pairs.unbind(-1)
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return torch.cat((nope, rotated.flatten(-2).to(x.dtype)), dim=-1)


def sink_scale(output: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor | None) -> torch.Tensor:
    """Include a zero-valued sink with per-head logit ``sinks`` in softmax.

    ``output`` is [tokens, heads, value_dim], ``lse`` is [tokens, heads].
    sigmoid(lse - sink) is stable even when the logits are very large.
    """
    if sinks is None:
        return output
    if lse.shape != output.shape[:2] or sinks.shape != output.shape[1:2]:
        raise ValueError("HYV4 sink requires one LSE per token/head and one sink per local head")
    factor = torch.sigmoid(lse.float() - sinks.float().unsqueeze(0))
    return (output.float() * factor.unsqueeze(-1)).to(output.dtype)


class HYV4OutputGate(nn.Module):
    """Expose either HYV4 gate layout through the MLA elementwise-gate API."""

    def __init__(self, linear: nn.Module, headwise: bool, value_dim: int):
        super().__init__()
        self.linear = linear
        self.headwise = headwise
        self.value_dim = value_dim

    def forward(self, hidden_states):
        gate, _ = self.linear(hidden_states)
        if self.headwise:
            gate = gate.repeat_interleave(self.value_dim, dim=-1)
        return gate, None


def resolve_mxfp4(weight: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Decode packed E2M1 weights and group-32 E8M0 scales, one matrix at a time."""
    if weight.ndim != 2 or weight.shape[-1] % 16 or scales.shape != (weight.shape[0], weight.shape[1] // 16):
        raise ValueError("HYV4 MXFP4 requires a [rows, K/2] weight and [rows, K/32] scales")
    packed = weight.view(torch.uint8)
    encoded_scales = scales.view(torch.uint8).to(device=weight.device)
    values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=weight.device,
    )
    output = torch.empty(weight.shape[0], weight.shape[1] * 2, dtype=dtype, device=weight.device)
    rows_per_step = 1024
    for start in range(0, weight.shape[0], rows_per_step):
        data = packed[start : start + rows_per_step]
        codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).long()
        scale = encoded_scales[start : start + rows_per_step]
        scale = torch.exp2(scale.float() - 127).masked_fill(scale == 255, float("nan"))
        output[start : start + rows_per_step] = (values[codes] * scale.repeat_interleave(32, dim=-1)).to(dtype)
    return output
