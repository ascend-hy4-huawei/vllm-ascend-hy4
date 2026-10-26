# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.hy_v4.nvidia.model import HYV4Model
from vllm.models.hy_v4.nvidia.mtp import HYV4MTP

from vllm_ascend.patch.worker.patch_hy_v4 import AscendHYV4MLAAttention, HeadwiseGate, mrope_cos_sin


@pytest.mark.parametrize("interleaved", [False, True])
def test_mrope_tables_match_native_rotation(interleaved):
    with set_current_vllm_config(VllmConfig()):
        rope = MRotaryEmbedding(
            64,
            64,
            32,
            10000,
            False,
            torch.float32,
            mrope_section=[12, 10, 10],
            mrope_interleaved=interleaved,
        )
    positions = torch.tensor([[1, 2, 3], [4, 6, 2], [7, 1, 5]])
    values = torch.randn(3, 2, 64)
    expected, _ = rope.forward_native(positions, values, values.clone())
    cosine, sine = mrope_cos_sin(rope, positions)
    pairs = values.reshape(3, 2, 32, 2)
    rotated = torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1).flatten(-2)
    cosine = cosine[:, 0, 0, :32].repeat_interleave(2, dim=-1).unsqueeze(1)
    sine = sine[:, 0, 0, :32].repeat_interleave(2, dim=-1).unsqueeze(1)
    torch.testing.assert_close(values * cosine + rotated * sine, expected)


def test_headwise_gate_broadcasts_each_head_without_mixing_heads():
    projection = Mock(return_value=(torch.tensor([[1.0, -2.0]]), None))
    gate, bias = HeadwiseGate(projection, 3)(torch.zeros(1, 4))
    torch.testing.assert_close(gate, torch.tensor([[1.0, 1.0, 1.0, -2.0, -2.0, -2.0]]))
    assert bias is None


@pytest.mark.parametrize("scale_only", [False, True])
def test_hy4_loader_rejects_unpaired_indexer_weights(scale_only):
    model = HYV4Model.__new__(HYV4Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        num_hidden_layers=1,
        num_attention_heads=1,
        index_topk=2048,
        indexer_types=["full"],
        num_experts=0,
        tie_word_embeddings=False,
    )
    model.get_expert_mapping = Mock(return_value=[])
    tensor = torch.ones(2, 1, dtype=torch.uint8) if scale_only else torch.ones(2, 32).to(torch.float8_e4m3fn)
    suffix = "weight_scale" if scale_only else "weight"
    with (
        patch("vllm.models.hy_v4.nvidia.model.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm.models.hy_v4.nvidia.model.get_tensor_model_parallel_rank", return_value=0),
        pytest.raises(ValueError, match="Unpaired HY4 indexer WK"),
    ):
        model.load_weights([(f"layers.0.self_attn.indexer.wk.{suffix}", tensor)])


@pytest.mark.parametrize("scale_only", [False, True])
def test_mtp_loader_rejects_unpaired_indexer_weights(scale_only):
    model = HYV4MTP.__new__(HYV4MTP)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1, num_attention_heads=1, n_routed_experts=0)
    model.quant_config = None
    tensor = torch.ones(2, 1, dtype=torch.uint8) if scale_only else torch.ones(2, 32).to(torch.float8_e4m3fn)
    suffix = "weight_scale" if scale_only else "weight"
    with (
        patch("vllm.models.hy_v4.nvidia.mtp.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm.models.hy_v4.nvidia.mtp.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.models.hy_v4.nvidia.mtp.fused_moe_make_expert_params_mapping", return_value=[]),
        pytest.raises(ValueError, match="Unpaired HY4 indexer WK"),
    ):
        model.load_weights([(f"model.mtp_layers.0.self_attn.indexer.wk.{suffix}", tensor)])


@pytest.mark.parametrize("decode_cp,prefill_cp,message", [(2, 1, "global LSE merge"), (1, 2, "visual positions")])
def test_unsupported_context_parallel_modes_fail_explicitly(decode_cp, prefill_cp, message):
    attention = AscendHYV4MLAAttention.__new__(AscendHYV4MLAAttention)
    torch.nn.Module.__init__(attention)
    attention.is_sparse = True
    attention.q_lora_rank = 2048
    attention.rotary_emb = SimpleNamespace(mrope_section=[12, 10, 10])
    parallel = SimpleNamespace(decode_context_parallel_size=decode_cp, prefill_context_parallel_size=prefill_cp)
    with (
        patch(
            "vllm_ascend.patch.worker.patch_hy_v4.get_current_vllm_config",
            return_value=SimpleNamespace(parallel_config=parallel),
        ),
        pytest.raises(NotImplementedError, match=message),
    ):
        attention._make_mla_attention()
