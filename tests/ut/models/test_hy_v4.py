# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.models.hy_v4.nvidia import attention as native_attention
from vllm.models.hy_v4.nvidia.model import HYV4Model
from vllm.models.hy_v4.nvidia.mtp import HYV4MTP, HYV4MultiTokenPredictor

from vllm_ascend.patch.worker.patch_hy_v4 import AscendHYV4MLAAttention, HeadwiseGate, mrope_cos_sin
from vllm_ascend.quantization.configs.fp8_config import AscendFp8Config
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("quantization", [None, "modelopt_mxfp8", "fp8", "ascend"])
def test_native_constructor_preserves_projections_and_quantization(dtype, quantization):
    """Keep the same projection owners for floating and quantized models."""
    if quantization == "modelopt_mxfp8":
        quant_config = AscendModelOptMxFp8Config.from_config(
            {
                "quant_method": "modelopt",
                "quantization": {"quant_algo": "MXFP8", "kv_cache_quant_algo": None, "exclude_modules": []},
            }
        )
    elif quantization == "fp8":
        quant_config = AscendFp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    elif quantization == "ascend":
        quant_config = AscendModelSlimConfig({"model.layers.1.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC"})
    else:
        quant_config = None

    class Projection(torch.nn.Module):
        def __init__(self, *args, quant_config=None, **kwargs):
            super().__init__()
            self.quant_config = quant_config

    class Wrapper(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.modules = args[8]
            self.quant_config = args[10]
            self.topk_indices_buffer = self.modules.topk_indices_buffer
            self.mla_attn = SimpleNamespace(impl=SimpleNamespace())

    config = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["sparse_attention", "sparse_attention"],
        indexer_types=["full", "shared"],
        index_topk=4,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        gated_mla=True,
        gating_type="elementwise",
        learnable_sink=True,
    )
    parallel = SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1)
    topk = torch.zeros(2, 4, dtype=torch.int32)
    with ExitStack() as stack:
        for name in (
            "ColumnParallelLinear",
            "MergedColumnParallelLinear",
            "ReplicatedLinear",
            "RowParallelLinear",
            "RMSNorm",
        ):
            stack.enter_context(patch.object(native_attention, name, Projection))
        stack.enter_context(patch.object(native_attention, "get_tensor_model_parallel_world_size", return_value=1))
        stack.enter_context(patch.object(native_attention, "get_attn_backend"))
        stack.enter_context(patch.object(native_attention, "get_rope", return_value=torch.nn.Identity()))
        stack.enter_context(patch.object(native_attention, "hpc_gated_mla_supported", return_value=False))
        stack.enter_context(
            patch(
                "vllm_ascend.patch.worker.patch_hy_v4.get_current_vllm_config",
                return_value=SimpleNamespace(parallel_config=parallel),
            )
        )
        stack.enter_context(patch("vllm_ascend.patch.worker.patch_hy_v4.MultiHeadLatentAttentionWrapper", Wrapper))
        stack.callback(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(dtype)
        attention = AscendHYV4MLAAttention(
            vllm_config=SimpleNamespace(),
            config=config,
            hidden_size=8,
            num_heads=2,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=8,
            q_lora_rank=4,
            kv_lora_rank=4,
            max_position_embeddings=32,
            cache_config=SimpleNamespace(cache_dtype="auto"),
            quant_config=quant_config,
            prefix="model.layers.1.self_attn",
            topk_indices_buffer=topk,
            layer_idx=1,
        )
    wrapper = attention.mla_attn
    assert wrapper.quant_config is quant_config
    assert wrapper.modules.fused_qkv_a_proj is attention.fused_qkv_a_proj
    assert wrapper.modules.o_proj is attention.o_proj
    assert wrapper.modules.g_proj is attention.linear_gate
    assert attention.o_proj.quant_config is quant_config
    assert attention.skip_topk and attention.indexer is None
    assert attention.topk_indices_buffer is topk
    assert wrapper.mla_attn.impl.learnable_sink_param is attention.learnable_sink_param


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("provided_embeddings", [False, True])
def test_mtp_keeps_token_embeddings_two_dimensional(multimodal, provided_embeddings):
    class DraftBlock(torch.nn.Module):
        def forward(self, input_ids, positions, previous_hidden_states, inputs_embeds):
            return torch.cat([inputs_embeds, previous_hidden_states], dim=-1)

    model = HYV4MultiTokenPredictor.__new__(HYV4MultiTokenPredictor)
    torch.nn.Module.__init__(model)
    model.embed_tokens = torch.nn.Embedding.from_pretrained(torch.arange(16).float().view(4, 4))
    model.spec_step_idx = 0
    model.num_mtp_layers = 1
    model.mtp_start_layer_idx = 78
    model.layers = torch.nn.ModuleDict({"78": DraftBlock()})
    token_ids = torch.tensor([1, 2])
    positions = torch.tensor([[0, 1], [1, 0], [2, 0]]) if multimodal else torch.tensor([0, 1])
    previous = torch.ones(2, 4)
    embeddings = model.embed_tokens(token_ids) if provided_embeddings else None
    result = model(token_ids, positions, previous, embeddings)
    assert result.shape == (2, 8)
    torch.testing.assert_close(result[0, :4], torch.zeros(4))
    torch.testing.assert_close(result[1, :4], model.embed_tokens(token_ids)[1])
    torch.testing.assert_close(result[:, 4:], previous)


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
