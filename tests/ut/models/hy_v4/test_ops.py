# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Real-tensor numerical tests, also runnable without vLLM/torch_npu.

Use --confcutdir=tests/ut/models/hy_v4 to run this directory in a CPU-only
environment without loading the repository's vLLM-dependent UT conftest.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("hyv4_ops_under_test", ROOT / "vllm_ascend/models/hy_v4/ops.py")
ops = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ops)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens,heads", [(1, 1), (5, 3)])
def test_sink_matches_explicit_zero_value_token(dtype, tokens, heads):
    generator = torch.Generator().manual_seed(12)
    scores = torch.randn(tokens, heads, 9, generator=generator)
    values = torch.randn(tokens, heads, 9, 7, generator=generator)
    sinks = torch.linspace(-2, 2, heads)
    output = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2).to(dtype)
    actual = ops.sink_scale(output, scores.logsumexp(-1), sinks)
    probabilities = torch.cat((scores, sinks.expand(tokens, -1).unsqueeze(-1)), dim=-1).softmax(-1)
    expected = (probabilities[..., :-1].unsqueeze(-1) * values).sum(-2).to(dtype)
    torch.testing.assert_close(actual, expected, atol=0.008 if dtype == torch.bfloat16 else 1e-6, rtol=0.008)


def test_sink_is_counted_once_when_merging_cached_context():
    scores = torch.tensor([[[1.0, -2.0, 3.0, 0.5]]])
    values = torch.tensor([[[[1.0, 2.0], [3.0, -2.0], [4.0, 1.0], [-1.0, 3.0]]]])
    sink = torch.tensor([2.0])
    current, cached = scores[..., :2], scores[..., 2:]
    current_out = (current.softmax(-1).unsqueeze(-1) * values[..., :2, :]).sum(-2)
    cached_out = (cached.softmax(-1).unsqueeze(-1) * values[..., 2:, :]).sum(-2)
    current_lse = current.logsumexp(-1)
    current_out = ops.sink_scale(current_out, current_lse, sink)
    current_lse = torch.logaddexp(current_lse, sink)
    cached_lse = cached.logsumexp(-1)
    total_lse = torch.logaddexp(current_lse, cached_lse)
    merged = current_out * (current_lse - total_lse).exp().unsqueeze(-1)
    merged += cached_out * (cached_lse - total_lse).exp().unsqueeze(-1)
    reference = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
    expected = ops.sink_scale(reference, scores.logsumexp(-1), sink)
    torch.testing.assert_close(merged, expected)


def test_sink_extreme_logits_and_disabled_path():
    output = torch.ones(2, 1, 3)
    actual = ops.sink_scale(output, torch.tensor([[10000.0], [-10000.0]]), torch.tensor([0.0]))
    torch.testing.assert_close(actual[0], torch.ones(1, 3))
    torch.testing.assert_close(actual[1], torch.zeros(1, 3))
    assert ops.sink_scale(output, torch.empty(0), None) is output
    with pytest.raises(ValueError, match="per token/head"):
        ops.sink_scale(output, torch.zeros(1, 2), torch.zeros(1))


@pytest.mark.parametrize("interleaved", [False, True])
def test_mrope_selects_each_axis_with_upstream_frequency_layout(interleaved):
    positions = torch.tensor([[1, 2], [3, 4], [5, 6]])
    cache = torch.arange(7 * 12).reshape(7, 12).float()
    rotary = SimpleNamespace(cos_sin_cache=cache, mrope_section=[2, 2, 2], mrope_interleaved=interleaved)
    cos, sin = ops.mla_rope_tables(rotary, positions, torch.float32)
    axes = [0, 1, 2, 0, 1, 2] if interleaved else [0, 0, 1, 1, 2, 2]
    expected_cos = torch.stack([cache[positions[axis], channel] for channel, axis in enumerate(axes)], dim=-1)
    expected_sin = torch.stack([cache[positions[axis], channel + 6] for channel, axis in enumerate(axes)], dim=-1)
    torch.testing.assert_close(cos[:, 0, 0], expected_cos.repeat(1, 2))
    torch.testing.assert_close(sin[:, 0, 0], expected_sin.repeat(1, 2))


def test_hyv4_default_mrope_has_temporal_tail():
    cache = torch.arange(10 * 64).reshape(10, 64).float()
    positions = torch.tensor([[1], [2], [3]])
    rotary = SimpleNamespace(cos_sin_cache=cache, mrope_section=[12, 10, 10], mrope_interleaved=True)
    cos, _ = ops.mla_rope_tables(rotary, positions, torch.float32)
    assert cos[0, 0, 0, 30] == cache[1, 30]
    assert cos[0, 0, 0, 31] == cache[1, 31]
    assert cos[0, 0, 0, 28] == cache[2, 28]
    assert cos[0, 0, 0, 29] == cache[3, 29]


def test_text_and_equal_mrope_axes_use_identical_tables():
    rotary = SimpleNamespace(cos_sin_cache=torch.randn(20, 12), mrope_section=[2, 2, 2], mrope_interleaved=True)
    positions = torch.tensor([0, 3, 10])
    text = ops.mla_rope_tables(rotary, positions, torch.bfloat16)
    multimodal = ops.mla_rope_tables(rotary, positions.repeat(3, 1), torch.bfloat16)
    for actual, expected in zip(multimodal, text):
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (3, 1, 1, 12)
    with pytest.raises(ValueError, match="shape"):
        ops.mla_rope_tables(rotary, torch.zeros(2, 3).long(), torch.float32)
    rotary.mrope_section = [1, 1, 1]
    with pytest.raises(ValueError, match="partition"):
        ops.mla_rope_tables(rotary, positions.repeat(3, 1), torch.float32)


def test_indexer_rotates_last_interleaved_dims():
    x = torch.arange(2 * 3 * 8).reshape(2, 3, 8).float()
    angles = torch.tensor([[0.3, 0.7], [1.2, -0.2]])
    cos = angles.cos().repeat(1, 2).reshape(2, 1, 1, 4)
    sin = angles.sin().repeat(1, 2).reshape(2, 1, 1, 4)
    actual = ops.indexer_rope(x, cos, sin, 4)
    expected = x.clone()
    for token in range(2):
        for head in range(3):
            for pair in range(2):
                first = 4 + 2 * pair
                even, odd = x[token, head, first : first + 2]
                angle = angles[token, pair]
                expected[token, head, first] = even * angle.cos() - odd * angle.sin()
                expected[token, head, first + 1] = odd * angle.cos() + even * angle.sin()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[..., :4], x[..., :4], rtol=0, atol=0)
    assert ops.indexer_rope(x, cos, sin, 0) is x


@pytest.mark.parametrize("headwise", [False, True])
def test_output_gate_preserves_per_head_layout_and_weight_identity(headwise):
    class Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2 if headwise else 6, 4))

        def forward(self, x):
            return x @ self.weight.T, None

    linear = Linear()
    gate = ops.HYV4OutputGate(linear, headwise, 3)
    hidden = torch.randn(5, 4)
    actual = gate(hidden)[0]
    raw = linear(hidden)[0]
    expected = raw.repeat_interleave(3, dim=-1) if headwise else raw
    torch.testing.assert_close(actual, expected)
    assert next(gate.parameters()) is linear.weight


def test_mxfp4_decodes_all_nibbles_and_group_scales():
    codes = torch.arange(16, dtype=torch.uint8).repeat(4)
    packed = (codes[::2] | (codes[1::2] << 4)).reshape(1, -1)
    scales = torch.tensor([[126, 129]], dtype=torch.uint8)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    expected = torch.cat((values.repeat(2) * 0.5, values.repeat(2) * 4)).reshape(1, -1)
    for dtype in (torch.float32, torch.bfloat16):
        actual = ops.resolve_mxfp4(packed, scales, dtype)
        torch.testing.assert_close(actual, expected.to(dtype))
    scales[0, 0] = 255
    assert ops.resolve_mxfp4(packed, scales, torch.float32)[0, :32].isnan().all()
    with pytest.raises(ValueError, match="K/32"):
        ops.resolve_mxfp4(packed, scales[:, :1], torch.float32)
