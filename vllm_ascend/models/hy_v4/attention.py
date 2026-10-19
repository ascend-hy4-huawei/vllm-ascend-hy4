# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Checkpoint-compatible HYV4 projections around the Ascend MLA wrapper."""

from dataclasses import replace

import torch
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.hy_v4.nvidia.attention import _SPARSE_LAYER_TYPES, compute_skip_topk_layers
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import AttentionBackendFamily, get_current_hardware_profile
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
from vllm_ascend.ops.rotary_embedding import _record_cos_and_sin_cache
from vllm_ascend.utils import enable_sp, get_ascend_config

from .backend import HYV4IndexerBackend, HYV4MLABackend, HYV4SFABackend
from .ops import HYV4OutputGate, mla_rope_tables


class HYV4Indexer(nn.Module):
    """Only owns checkpoint weights/cache; IndexerWrapper owns NPU execution."""

    def __init__(self, config, hidden_size, q_lora_rank, quant_config, cache_config, prefix):
        super().__init__()
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk_tokens = config.index_topk
        self.q_lora_rank = q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self.topk_indices_buffer = None
        self.wq_b = ReplicatedLinear(
            q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.head_dim, self.n_head],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
        self.k_cache = DeepseekV32IndexerCache(
            head_dim=self.head_dim,
            dtype=torch.bfloat16,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )

    def get_ascend_indexer_backend_cls(self):
        return HYV4IndexerBackend


class HYV4MLAWrapper(AscendMultiHeadLatentAttention):
    @property
    def impl(self):
        # Preserve the upstream HYV4 attention/MTP inspection interface.
        return self.mla_attn.impl

    def forward(self, positions, hidden_states, kv_cache=None, attn_metadata=None):
        output = torch.empty_like(hidden_states)
        torch.ops.vllm.hy_v4_mla_forward(hidden_states, positions, output, self.prefix)
        return output


@eager_break_during_capture
def hy_v4_mla_forward(
    hidden_states: torch.Tensor, positions: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    context = get_forward_context()
    wrapper = context.no_compile_layers[layer_name]
    metadata = context.attn_metadata[wrapper.mla_attn.layer_name] if context.attn_metadata else None
    if metadata is not None:
        cos, sin = mla_rope_tables(wrapper.hyv4_rotary_emb, positions, hidden_states.dtype)
        if hasattr(metadata, "cos"):
            metadata = replace(metadata, cos=cos, sin=sin)
        else:
            decode_tokens = metadata.num_decode_tokens
            prefill = metadata.prefill
            decode = metadata.decode
            if prefill is not None:
                prefill = replace(prefill, cos=cos[decode_tokens:], sin=sin[decode_tokens:])
            if decode is not None:
                decode = replace(decode, cos=cos[:decode_tokens], sin=sin[:decode_tokens])
            metadata = replace(metadata, prefill=prefill, decode=decode)
    wrapper.impl.forward(wrapper.mla_attn.layer_name, hidden_states, wrapper.mla_attn.kv_cache, metadata, output)


def hy_v4_mla_forward_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="hy_v4_mla_forward",
    op_func=hy_v4_mla_forward,
    mutates_args=["output"],
    fake_impl=hy_v4_mla_forward_fake,
    dispatch_key="PrivateUse1",
)


class AscendHYV4MLAAttention(nn.Module):
    """Build NPU MLA directly, preserving upstream HYV4 weight names."""

    def __init__(
        self,
        vllm_config,
        config,
        hidden_size,
        num_heads,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        q_lora_rank,
        kv_lora_rank,
        max_position_embeddings=8192,
        cache_config=None,
        quant_config=None,
        prefix="",
        topk_indices_buffer=None,
        layer_idx=0,
    ):
        super().__init__()
        if get_current_hardware_profile().attention_backend_family != AttentionBackendFamily.STANDARD:
            raise NotImplementedError("HYV4 requires the standard Ascend attention backend; 310P is unsupported")
        ascend_config = get_ascend_config()
        if ascend_config.enable_dsa_cp or enable_sp() or ascend_config.enable_kv_nz:
            raise NotImplementedError(
                "HYV4 requires local token layout and ND KV cache; disable FlashComm/DSA-CP/KV-NZ"
            )
        self.config = config
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.prefix = prefix
        self.max_position_embeddings = max_position_embeddings
        self.layer_idx = self.layer_id = layer_idx
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size:
            raise ValueError("HYV4 attention heads must be divisible by tensor_parallel_size")
        self.num_local_heads = num_heads // tp_size
        self.scaling = self.qk_head_dim**-0.5
        layer_types = getattr(config, "layer_types", ())
        self.is_sparse = (
            hasattr(config, "index_topk")
            and layer_idx < len(layer_types)
            and layer_types[layer_idx] in _SPARSE_LAYER_TYPES
        )
        shared_layers = compute_skip_topk_layers(config)
        skip_topk = self.is_sparse and layer_idx in shared_layers
        if layer_idx >= config.num_hidden_layers:
            skip_topk = False
        if skip_topk and not any(
            i not in shared_layers and layer_types[i] in _SPARSE_LAYER_TYPES for i in range(layer_idx)
        ):
            raise ValueError("A shared HYV4 indexer layer must follow a sparse layer that computes top-k")
        self.create_indexer = self.is_sparse and not skip_topk
        if self.is_sparse and (q_lora_rank is None or topk_indices_buffer is None):
            raise ValueError("HYV4 sparse MLA requires q_lora_rank and a shared top-k buffer")

        self.fused_qkv_a_proj = self.kv_a_proj_with_mqa = None
        self.q_a_layernorm = self.q_b_proj = self.q_proj = None
        if q_lora_rank is not None:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                hidden_size,
                [q_lora_rank, kv_lora_rank + qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
            self.q_a_layernorm = RMSNorm(q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(
                q_lora_rank,
                num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.q_proj = ColumnParallelLinear(
                hidden_size,
                num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                hidden_size,
                kv_lora_rank + qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )
        # MRotaryEmbedding does not publish scalar lookup tables itself. Own
        # them on this rotary module so sleep/wake can restore the storage.
        if not hasattr(self.rotary_emb, "_hyv4_cos_cache"):
            cos, sin = self.rotary_emb.cos_sin_cache.chunk(2, dim=-1)
            self.rotary_emb.register_buffer("_hyv4_cos_cache", cos.repeat(1, 2), persistent=False)
            self.rotary_emb.register_buffer("_hyv4_sin_cache", sin.repeat(1, 2), persistent=False)
        _record_cos_and_sin_cache(self.rotary_emb._hyv4_cos_cache, self.rotary_emb._hyv4_sin_cache)
        self.indexer_rope_emb = self.rotary_emb if self.create_indexer else None
        self.indexer = (
            HYV4Indexer(config, hidden_size, q_lora_rank, quant_config, cache_config, f"{prefix}.indexer")
            if self.create_indexer
            else None
        )

        self.gated_mla = bool(getattr(config, "gated_mla", False))
        self.use_hpc_gated_mla = False
        self.linear_gate = None
        gate = None
        if self.gated_mla:
            if config.gating_type not in ("headwise", "elementwise"):
                raise ValueError(f"Unknown HYV4 gate type: {config.gating_type}")
            headwise = config.gating_type == "headwise"
            gate_dim = 1 if headwise else v_head_dim
            self.gate_projection_size_per_head = gate_dim
            self.linear_gate = ColumnParallelLinear(
                hidden_size,
                num_heads * gate_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.linear_gate",
            )
            gate = HYV4OutputGate(self.linear_gate, headwise, v_head_dim)
        self.learnable_sink = bool(getattr(config, "learnable_sink", False))
        if self.learnable_sink:
            self.learnable_sink_param = nn.Parameter(torch.empty(self.num_local_heads, dtype=torch.float32))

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
            indexer_rotary_emb=self.indexer_rope_emb,
            is_sparse=self.is_sparse,
            topk_indices_buffer=topk_indices_buffer,
            g_proj=gate,
        )
        self.mla_attn = HYV4MLAWrapper(
            hidden_size,
            self.num_local_heads,
            self.scaling,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            q_lora_rank,
            kv_lora_rank,
            modules,
            cache_config,
            quant_config,
            prefix,
            skip_topk=skip_topk,
            attn_backend=HYV4SFABackend if self.is_sparse else HYV4MLABackend,
        )
        self.mla_attn.hyv4_rotary_emb = self.rotary_emb
        self.mla_attn.impl.hyv4_sinks = self.learnable_sink_param if self.learnable_sink else None
        if self.is_sparse:
            # Frequency/pattern sharing also needs producers to publish their
            # selections, even when config.indexer_types is not present.
            self.mla_attn.impl.use_index_cache = True
            self.mla_attn.impl.head_dim = config.index_head_dim

    @property
    def skip_topk(self):
        return self.mla_attn.skip_topk

    @skip_topk.setter
    def skip_topk(self, value):
        self.mla_attn.skip_topk = value

    @property
    def topk_indices_buffer(self):
        return self.mla_attn.topk_indices_buffer

    @topk_indices_buffer.setter
    def topk_indices_buffer(self, value):
        self.mla_attn.topk_indices_buffer = value

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        if llama_4_scaling is not None:
            raise NotImplementedError("HYV4's Ascend MLA adapter does not implement llama_4_scaling")
        return self.mla_attn(positions, hidden_states)
