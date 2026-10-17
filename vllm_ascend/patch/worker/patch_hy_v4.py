# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.models.hy_v4.nvidia import attention as hy_v4_attention
from vllm.models.hy_v4.nvidia import model as hy_v4_model
from vllm.models.hy_v4.nvidia.attention import HYV4MLAAttention, Indexer

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.ops.rotary_embedding import _record_cos_and_sin_cache


def mrope_cos_sin(rotary_emb, positions):
    """Select time/height/width frequencies before interleaved MLA RoPE."""
    cosine, sine = rotary_emb.cos_sin_cache[positions].chunk(2, dim=-1)
    section = rotary_emb.mrope_section
    if rotary_emb.mrope_interleaved:
        frequencies = torch.arange(cosine.shape[-1], device=positions.device)
        height = (frequencies % 3 == 1) & (frequencies <= 3 * section[1])
        width = (frequencies % 3 == 2) & (frequencies <= 3 * section[2])
        cosine = torch.where(height, cosine[1], torch.where(width, cosine[2], cosine[0]))
        sine = torch.where(height, sine[1], torch.where(width, sine[2], sine[0]))
    else:
        cosine = torch.cat([chunk[i] for i, chunk in enumerate(cosine.split(section, dim=-1))], dim=-1)
        sine = torch.cat([chunk[i] for i, chunk in enumerate(sine.split(section, dim=-1))], dim=-1)
    return cosine.repeat(1, 2)[:, None, None, :], sine.repeat(1, 2)[:, None, None, :]


class AscendHYV4Indexer(Indexer):
    # HY4 preserves [nope, pe], unlike the DeepSeek indexer layout.
    rope_dim_at_end = True
    is_rope_neox_style = False

    def get_ascend_indexer_backend_cls(self):
        return AscendSFAIndexerBackend


class HeadwiseGate(nn.Module):
    def __init__(self, projection: nn.Module, head_dim: int):
        super().__init__()
        self.projection = projection
        self.head_dim = head_dim

    def forward(self, hidden_states):
        gates, bias = self.projection(hidden_states)
        return gates.repeat_interleave(self.head_dim, dim=-1), bias


class AscendHYV4MLAAttention(HYV4MLAAttention):
    """Reuse NVIDIA's constructor and replace only the NPU attention call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mla_attn = self._make_mla_attention(**vars(self.mla_attn))

    def _resolve_sink_backend(self, kv_cache_dtype):
        # The NPU wrapper validates and selects the real SFA backend below.
        return AscendSFABackend

    def _force_sparse_mqa(self):
        # SFA serves both prefill and decode through its sparse entry point.
        pass

    def _make_mla_attention(self, **kwargs):
        if not self.is_sparse:
            raise NotImplementedError("Ascend HY4 currently requires DSA attention layers.")
        if self.q_lora_rank is None:
            raise ValueError("HY4 DSA requires q_lora_rank.")
        # Sink rescaling must follow the global softmax merge under DCP.
        parallel = get_current_vllm_config().parallel_config
        if parallel.decode_context_parallel_size > 1:
            raise NotImplementedError("HY4 learnable sinks with DCP require a global LSE merge.")
        if getattr(self.rotary_emb, "mrope_section", None):
            if parallel.prefill_context_parallel_size > 1:
                raise NotImplementedError("HY4 VL MRoPE with PCP requires sharded visual positions.")
            rotary = self.rotary_emb
            if not hasattr(rotary, "_hy4_cos_cache"):
                cosine, sine = rotary.cos_sin_cache.chunk(2, dim=-1)
                rotary.register_buffer("_hy4_cos_cache", cosine.repeat(1, 2), persistent=False)
                rotary.register_buffer("_hy4_sin_cache", sine.repeat(1, 2), persistent=False)
            _record_cos_and_sin_cache(rotary._hy4_cos_cache, rotary._hy4_sin_cache)
        gate = self.linear_gate
        if gate is not None and self.config.gating_type == "headwise":
            gate = HeadwiseGate(gate, self.v_head_dim)
        modules = MLAModules(
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=self.rotary_emb,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa,
            q_a_layernorm=self.q_a_layernorm,
            q_b_proj=self.q_b_proj,
            q_proj=self.q_proj,
            indexer=self.indexer,
            is_sparse=self.is_sparse,
            topk_indices_buffer=kwargs["topk_indices_buffer"],
            indexer_rotary_emb=self.indexer_rope_emb,
            g_proj=gate,
        )
        wrapper = MultiHeadLatentAttentionWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            modules,
            kwargs["cache_config"],
            kwargs["quant_config"],
            self.prefix,
            skip_topk=self.skip_topk,
        )
        wrapper.mla_attn.impl.learnable_sink_param = getattr(self, "learnable_sink_param", None)
        return wrapper

    @property
    def topk_indices_buffer(self):
        return self.mla_attn.topk_indices_buffer

    @topk_indices_buffer.setter
    def topk_indices_buffer(self, buffer):
        self.mla_attn.topk_indices_buffer = buffer

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        if positions.ndim == 2:
            metadata = get_forward_context().attn_metadata
            if metadata is not None:
                cosine, sine = mrope_cos_sin(self.rotary_emb, positions)
                attention = self.mla_attn.mla_attn
                metadata[attention.layer_name].cos = cosine
                metadata[attention.layer_name].sin = sine
                indexer = attention.impl.indexer
                if indexer is not None:
                    metadata[indexer.k_cache.prefix].cos = cosine
                    metadata[indexer.k_cache.prefix].sin = sine
        return self.mla_attn(positions, hidden_states)


def _defer_mla_initialization(**kwargs):
    # NVIDIA builds every projection, gate and indexer first. Keep its MLA
    # arguments until the subclass attaches the NPU wrapper, so no discarded
    # attention layer registers an extra KV cache or owns duplicate weights.
    return SimpleNamespace(**kwargs)


hy_v4_attention.Indexer = AscendHYV4Indexer
hy_v4_attention.MLAAttention = _defer_mla_initialization
hy_v4_attention.HYV4MLAAttention = AscendHYV4MLAAttention
hy_v4_model.HYV4MLAAttention = AscendHYV4MLAAttention
