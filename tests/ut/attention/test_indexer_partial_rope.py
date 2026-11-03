# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import indexer


@pytest.mark.parametrize("heads", [1, 32])
@pytest.mark.parametrize("neox", [False, True])
def test_tail_rope_returns_original_tensor(heads, neox):
    backend = SimpleNamespace(qk_rope_head_dim=64, head_dim=128, rope_dim_at_end=True, is_rope_neox_style=neox)
    x = torch.randn(8, heads, 128)
    cos = torch.ones(8, 1, 1, 64)
    sin = torch.zeros_like(cos)
    with (
        patch.object(indexer, "HAS_TRITON", True),
        patch.object(indexer, "rope_partial_inplace", return_value=x) as partial,
        patch.object(indexer, "rope_forward_triton_siso") as original,
    ):
        assert indexer.AscendSFAIndexerBackend._apply_rope(backend, x, cos, sin) is x
    args, kwargs = partial.call_args
    assert args[0] is x
    assert args[1].shape == args[2].shape == (8, 64)
    assert kwargs == {"rope_dim": 64, "rope_offset": 64, "is_neox_style": neox}
    original.assert_not_called()


def test_prefix_rope_keeps_existing_dispatch():
    backend = SimpleNamespace(qk_rope_head_dim=64, head_dim=128, rope_dim_at_end=False, is_rope_neox_style=True)
    x = torch.randn(8, 32, 128)
    cos = torch.ones(8, 64)
    with (
        patch.object(indexer, "HAS_TRITON", True),
        patch.object(indexer, "rope_partial_inplace") as partial,
        patch.object(indexer, "rope_forward_triton_siso", return_value=x) as original,
    ):
        assert indexer.AscendSFAIndexerBackend._apply_rope(backend, x, cos, cos) is x
    original.assert_called_once()
    partial.assert_not_called()


@pytest.mark.parametrize("neox", [False, True])
def test_tail_rope_without_triton_keeps_native_fallback(neox):
    backend = SimpleNamespace(qk_rope_head_dim=64, head_dim=128, rope_dim_at_end=True, is_rope_neox_style=neox)
    x = torch.randn(8, 1, 128)
    cos = torch.ones(8, 64)
    with (
        patch.object(indexer, "HAS_TRITON", False),
        patch.object(indexer, "rope_partial_inplace") as partial,
        patch.object(indexer.torch_npu, "npu_rotary_mul", side_effect=lambda pe, *_: pe),
        patch.object(indexer.torch_npu, "npu_interleave_rope", side_effect=lambda pe, *_: pe),
    ):
        out = indexer.AscendSFAIndexerBackend._apply_rope(backend, x, cos, cos)
    assert torch.equal(out, x)
    partial.assert_not_called()
