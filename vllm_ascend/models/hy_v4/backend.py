# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HYV4 additions to the shared Ascend MLA and lightning-indexer backends."""

from dataclasses import replace

import torch
import torch.nn.functional as F
import torch_npu

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.device.device_op import DeviceOperator

from .ops import indexer_rope, sink_scale


def _fia_lse(lse, tokens, heads):
    # FIA TND returns either [heads, tokens] or [tokens, heads, 1].
    if lse.ndim == 2:
        return lse.transpose(0, 1)
    return lse.reshape(tokens, heads)


class HYV4IndexerBackend(AscendSFAIndexerBackend):
    def _apply_rotary(self, x, cos, sin):
        return indexer_rope(x, cos, sin, self.qk_rope_head_dim)

    def _select_topk(self, query, weights, indexer, metadata, query_scale):
        if query_scale is not None:
            raise NotImplementedError("HYV4's indexer adapter requires an unquantized indexer cache")
        indices, _ = torch_npu.npu_lightning_indexer(
            query=query,
            key=self.k_cache.kv_cache[0],
            weights=weights,
            actual_seq_lengths_query=metadata.actual_seq_lengths_query,
            actual_seq_lengths_key=metadata.actual_seq_lengths_key,
            block_table=metadata.block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.topk_tokens,
            sparse_mode=3,
        )
        return indices

    def forward(self, hidden_states, q_c, k_hidden_states, indexer_metadata, *args, **kwargs):
        metadata = replace(indexer_metadata, topk_selector=self._select_topk)
        return super().forward(hidden_states, q_c, k_hidden_states, metadata, *args, **kwargs)


class HYV4SFAImpl(AscendSFAImpl):
    def _fused_preprocess_type(self):
        # MRoPE and the checkpoint's indexer layout are implemented explicitly.
        return None

    def _resolve_preprocess_type(self, act_dtype):
        return PreprocessType.NATIVE

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata):
        super()._prepare_indexer_metadata(indexer_metadata, attn_metadata)
        # The generic builder sees scalar cache offsets. HYV4's caller provides
        # the actual T/H/W frequencies for both MLA and its lightning indexer.
        indexer_metadata.cos = attn_metadata.cos
        indexer_metadata.sin = attn_metadata.sin

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        sinks = getattr(self, "hyv4_sinks", None)
        result = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
            return_lse=sinks is not None,
        )
        if sinks is None:
            return result
        output, softmax_max, softmax_sum = result
        # SFA PA_BSND statistics are [kv_heads, tokens, query_heads/kv_heads].
        lse = softmax_max.float() + softmax_sum.float().log()
        lse = lse.permute(1, 0, 2).reshape(output.shape[:2])
        return sink_scale(output, lse, sinks)


class HYV4MLAImpl(AscendMLAImpl):
    def _fused_preprocess_type(self):
        return None

    def process_weights_after_loading(self, act_dtype):
        # Native FP8 resolves this absorbed projection to the activation dtype.
        # The shared dense MLA implementation also checks its method class.
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        if self.kv_b_proj.weight.dtype != act_dtype:
            raise ValueError("HYV4 kv_b_proj must be dequantized before MLA weight absorption")
        self.kv_b_proj.quant_method = AscendUnquantizedLinearMethod()
        self.enable_mlapo = False
        super().process_weights_after_loading(act_dtype)

    def _compute_prefill_context(
        self,
        q_nope,
        q_pe,
        kv_cache,
        rope_dim,
        attn_metadata,
        prefix_output,
        prefix_lse,
    ):
        sinks = getattr(self, "hyv4_sinks", None)
        if sinks is not None:
            tokens = prefix_output.shape[0]
            lse = _fia_lse(prefix_lse, tokens, self.num_heads)
            prefix_output = sink_scale(prefix_output, lse, sinks)
            # Add the sink once, to the current-token partition. The shared
            # chunked-context merger then combines this partition with cached
            # context; adding it to every context chunk would count it twice.
            prefix_lse = torch.logaddexp(lse.float(), sinks.float().unsqueeze(0))
            prefix_lse = prefix_lse.transpose(0, 1)
        return super()._compute_prefill_context(
            q_nope,
            q_pe,
            kv_cache,
            rope_dim,
            attn_metadata,
            prefix_output,
            prefix_lse,
        )

    def _forward_decode(self, decode_preprocess_res, block_size, attn_metadata):
        # Use FIA's TND path so variable query lengths (including MTP
        # verification) and a full per-head LSE have the same contract.
        result = decode_preprocess_res
        meta = attn_metadata.decode
        assert meta is not None
        query = result.ql_nope
        query_rope = result.q_pe
        assert query is not None and query_rope is not None
        assert result.k_nope is not None and result.k_pe is not None
        tokens = query.shape[0]
        if self.head_padding:
            query = F.pad(query, (0, 0, 0, self.head_padding))
            query_rope = F.pad(query_rope, (0, 0, 0, self.head_padding))
        key = result.k_nope.view(-1, self.num_kv_heads, block_size, self.kv_lora_rank)
        key_rope = result.k_pe.view(-1, self.num_kv_heads, block_size, self.qk_rope_head_dim)
        output, lse = torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            key,
            key,
            query_rope=query_rope.contiguous(),
            key_rope=key_rope,
            num_heads=self.num_heads_padded,
            num_key_value_heads=self.num_kv_heads,
            input_layout="TND",
            scale=self.scale,
            block_table=meta.block_table,
            block_size=block_size,
            actual_seq_lengths=meta.actual_seq_lengths_q,
            actual_seq_lengths_kv=meta.seq_lens_list,
            atten_mask=meta.attn_mask,
            sparse_mode=3,
            softmax_lse_flag=True,
        )
        output = output[:, : self.num_heads]
        lse = _fia_lse(lse, tokens, self.num_heads_padded)[:, : self.num_heads]
        output = sink_scale(output, lse, getattr(self, "hyv4_sinks", None))
        # The shared _v_up_proj consumes [heads, tokens, latent_dim].
        return self._v_up_proj(output.transpose(0, 1).contiguous())


class HYV4MLABackend(AscendMLABackend):
    @staticmethod
    def is_mla():
        return True

    @staticmethod
    def get_impl_cls():
        return HYV4MLAImpl


class HYV4SFABackend(AscendSFABackend):
    @staticmethod
    def is_mla():
        return True

    @staticmethod
    def get_impl_cls():
        return HYV4SFAImpl
