# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.ops.triton.rope import rope_forward_triton_siso, rope_partial_inplace
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.fixture(scope="module", autouse=True)
def initialize_device():
    torch.npu.set_device("npu:0")
    init_device_properties_triton()


def coefficients(tokens, dtype=torch.float32):
    phase = torch.arange(tokens, dtype=torch.float64)[:, None] * (
        10000000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    )
    return tuple(table.to(device="npu:0", dtype=dtype) for table in (phase.cos(), phase.sin()))


def reference(x, cos, sin, offset, neox):
    out = x.cpu().double().clone()
    segment = out[..., offset : offset + 64].clone()
    a, b = (segment[..., :32], segment[..., 32:]) if neox else (segment[..., ::2], segment[..., 1::2])
    c, s = cos.cpu().double()[:, None, :32], sin.cpu().double()[:, None, :32]
    first, second = a * c - b * s, b * c + a * s
    if neox:
        out[..., offset : offset + 32] = first
        out[..., offset + 32 : offset + 64] = second
    else:
        out[..., offset : offset + 64 : 2] = first
        out[..., offset + 1 : offset + 64 : 2] = second
    return out


@pytest.mark.parametrize("tokens", [1, 8, 32, 257, 2048, 8192])
@pytest.mark.parametrize("heads", [1, 32])
@pytest.mark.parametrize("neox", [False, True])
def test_fp32_tail(tokens, heads, neox):
    x = torch.randn(tokens, heads, 128, device="npu:0")
    cos, sin = coefficients(tokens)
    before = x.cpu()
    expected = reference(x, cos, sin, 64, neox)
    out = rope_partial_inplace(x, cos, sin, rope_dim=64, rope_offset=64, is_neox_style=neox)
    assert out is x
    assert torch.equal(out.cpu()[..., :64], before[..., :64])
    assert (out.cpu().double() - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads", [1, 32])
@pytest.mark.parametrize("neox", [False, True])
def test_matches_existing_chain(dtype, heads, neox):
    x = torch.randn(32, heads, 128, device="npu:0", dtype=dtype)
    cos, sin = coefficients(32, dtype)
    tail = rope_forward_triton_siso(x[..., 64:].contiguous(), cos, sin, rope_dim=64, is_neox_style=neox)
    expected = torch.cat((x[..., :64], tail), dim=-1)
    actual = rope_partial_inplace(x, cos, sin, rope_dim=64, rope_offset=64, is_neox_style=neox)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("offset", [0, 32, 64])
@pytest.mark.parametrize("neox", [False, True])
def test_strided_storage(offset, neox):
    backing = torch.randn(66, 64, 160, device="npu:0")
    view = backing[::2, ::2, 16:144]
    cos, sin = coefficients(33)
    expected = backing.cpu().double()
    expected[::2, ::2, 16:144] = reference(view, cos, sin, offset, neox)
    assert rope_partial_inplace(view, cos, sin, rope_dim=64, rope_offset=offset, is_neox_style=neox) is view
    assert (backing.cpu().double() - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize("neox", [False, True])
def test_cache_positions(neox):
    cos, sin = coefficients(64)
    cache = torch.cat((cos, sin), dim=-1)
    positions = torch.arange(31, -1, -1, device="npu:0")
    x = torch.randn(32, 32, 128, device="npu:0")
    expected = reference(x, cos[positions], sin[positions], 64, neox)
    out = rope_partial_inplace(
        x, rope_dim=64, rope_offset=64, is_neox_style=neox, cos_sin_cache=cache, positions=positions
    )
    assert (out.cpu().double() - expected).abs().max().item() < 1e-5


@pytest.mark.parametrize("layout", ["columns", "heads", "tokens"])
def test_rejects_unsupported_layout(layout):
    if layout == "columns":
        x = torch.empty(32, 32, 256, device="npu:0")[..., ::2]
    elif layout == "heads":
        x = torch.empty(32, 1, 128, device="npu:0").expand(32, 32, 128)
    else:
        x = torch.empty(1, 32, 128, device="npu:0").expand(32, 32, 128)
    cos, sin = coefficients(32)
    with pytest.raises(ValueError):
        rope_partial_inplace(x, cos, sin, rope_dim=64, rope_offset=64)


def test_empty():
    x = torch.empty(0, 32, 128, device="npu:0")
    cos, sin = coefficients(0)
    assert rope_partial_inplace(x, cos, sin, rope_dim=64, rope_offset=64) is x


@pytest.mark.parametrize("dim,offset", [(0, 0), (63, 0), (64, -1), (64, 65)])
def test_rejects_invalid_segment(dim, offset):
    x = torch.empty(8, 32, 128, device="npu:0")
    cos, sin = coefficients(8)
    with pytest.raises(ValueError):
        rope_partial_inplace(x, cos, sin, rope_dim=dim, rope_offset=offset)


@pytest.mark.parametrize("heads", [1, 32])
def test_indexer_tail_integration(heads):
    backend = SimpleNamespace(qk_rope_head_dim=64, head_dim=128, rope_dim_at_end=True, is_rope_neox_style=False)
    x = torch.randn(32, heads, 128, device="npu:0", dtype=torch.bfloat16)
    cos, sin = (table.repeat(1, 2) for table in coefficients(32, torch.bfloat16))
    expected_tail = rope_forward_triton_siso(x[..., 64:].contiguous(), cos, sin, rope_dim=64, is_neox_style=False)
    expected = torch.cat((x[..., :64], expected_tail), dim=-1)
    actual = AscendSFAIndexerBackend._apply_rope(backend, x, cos[:, None, None], sin[:, None, None])
    assert actual is x
    assert torch.equal(actual, expected)
