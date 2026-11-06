# SPDX-License-Identifier: Apache-2.0
"""HY4 sink-capable Ascend sparse MLA backend, mirroring the GPU model backend."""

import torch

from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    _view_cache_as_operator_pages,
    build_smla_metadata,
)
from vllm_ascend.attention.sparse_flash_mla import sparse_flash_mla
from vllm_ascend.device.device_op import DeviceOperator


def apply_attention_sink(
    output: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Include a per-head zero-value sink in normalized TND attention."""
    num_tokens, num_heads = output.shape[:2]
    maximum = softmax_max.float().reshape(num_tokens, num_heads)
    denominator = softmax_sum.float().reshape(num_tokens, num_heads)
    logsumexp = maximum + denominator.clamp_min(torch.finfo(torch.float32).tiny).log()
    factor = torch.sigmoid(logsumexp - sink.float().view(1, num_heads))
    return torch.where((denominator > 0).unsqueeze(-1), output * factor.unsqueeze(-1).to(output.dtype), 0)


def _sparse_mla_with_sink(query, cache, indices, metadata, scale, sink=None):
    """Attend to original latent KV, using the platform's NoPE operator."""
    cache = _view_cache_as_operator_pages(cache, metadata.block_size)
    if metadata.smla_metadata is not None:
        # The A5 DMA merges adjacent columns. Preserve the selected set while
        # sorting token positions and moving invalid padding to the end.
        sentinel = torch.iinfo(torch.int32).max
        sorted_indices = torch.where(indices >= 0, indices, sentinel).sort(dim=-1).values
        sorted_indices = torch.where(sorted_indices == sentinel, -1, sorted_indices)
        if sink is None and metadata.smla_sinks is None:
            raise RuntimeError("Sparse MLA requires persistent sinks owned by SparseMLAMetadataState.")
        # MTP and shared indexers can reuse selections while positions advance.
        # Count the actual left-aligned prefix on every call, including target
        # FULL graphs whose query shape still matches the metadata capacity.
        topk_length = metadata.smla_topk_length[: query.shape[0]]
        metadata.smla_topk_length.zero_()
        # The builder refreshes this persistent mask outside graph capture.
        # A Python token count used here would freeze at the captured batch size.
        valid = metadata.smla_valid_mask[: query.shape[0]]
        topk_length.copy_((sorted_indices >= 0).sum(dim=-1, dtype=torch.int32).masked_fill(~valid, 0))
        cu_seqlens_q = metadata.query_start_loc
        if query.shape[0] != metadata.smla_topk_length.shape[0]:
            # Eager and piecewise execution trim graph-padding query rows.
            cu_seqlens_q = cu_seqlens_q.clamp(max=query.shape[0])
        build_smla_metadata(
            metadata,
            metadata.smla_metadata,
            query.shape[1],
            query.shape[2],
            sorted_indices.shape[-1],
            cu_seqlens_q,
            topk_length,
        )
        result = sparse_flash_mla(
            query.contiguous(),
            ori_kv=cache,
            ori_sparse_indices=sorted_indices,
            ori_block_table=metadata.block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_ori_kv=metadata.seq_lens,
            ori_topk_length=topk_length,
            sinks=metadata.smla_sinks if sink is None else sink,
            metadata=metadata.smla_metadata,
            softmax_scale=scale,
            cmp_ratio=1,
            # Must match the mode the plan above was generated with.
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
        )
    else:
        result = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query.contiguous(),
            key=cache,
            value=cache,
            sparse_indices=indices,
            scale_value=scale,
            sparse_block_size=1,
            block_table=metadata.block_table,
            actual_seq_lengths_query=metadata.query_start_loc[1:].to(torch.int32),
            actual_seq_lengths_kv=metadata.seq_lens.to(torch.int32),
            query_rope=None,
            key_rope=None,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=sink is not None,
        )
        if sink is not None:
            return apply_attention_sink(*result, sink)
    return result[0]


class HYV4SFAImpl(AscendSFAImpl):
    """Apply HY4 sink normalization in model-owned kernel wrappers."""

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
        sink = getattr(self, "learnable_sink_param", None)
        if self.enable_sparse_sfa_turboquant:
            attn_out, softmax_max, softmax_sum = self._turboquant_sfa(
                self._tq_rotate_query(ql_nope, q_pe),
                kv_cache[0],
                topk_indices,
                attn_metadata.block_table if block_table is None else block_table,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                sparse_mode=3,
                return_softmax_lse=sink is not None,
            )
            if sink is not None:
                if softmax_max is None or softmax_sum is None:
                    raise RuntimeError("Attention sinks require softmax max/sum from the TurboQuant kernel.")
                attn_out = apply_attention_sink(attn_out, softmax_max, softmax_sum, sink)
            assert self.turboquant is not None
            return self.turboquant.inverse(attn_out)
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            if sink is None:
                return _sparse_mla_with_sink(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale)
            return _sparse_mla_with_sink(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale, sink=sink)
        if self.qk_rope_head_dim == 0:
            # Present packed NoPE cache with the logical page size used by its metadata.
            cache = kv_cache[0]
            kv_cache = (cache.view(-1, attn_metadata.block_size, *cache.shape[2:]), *kv_cache[1:])
        output = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
            return_lse=sink is not None,
        )
        if sink is not None:
            output, softmax_max, softmax_sum = output
            output = apply_attention_sink(output, softmax_max, softmax_sum, sink)
        if self.qk_rope_head_dim == 0:
            # As in floating NoPE, graph-capacity rows may be unwritten by the kernel.
            assert isinstance(output, torch.Tensor)
            valid = torch.arange(ql_nope.shape[0], device=ql_nope.device) < actual_seq_lengths_query[-1]
            output = output.masked_fill(~valid[:, None, None], 0)
        return output


class HYV4SFABackend(AscendSFABackend):
    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls():
        selected_impl = AscendSFABackend.get_impl_cls()
        if selected_impl is AscendSFAImpl:
            return HYV4SFAImpl

        # Preserve the selected communication/cache implementation's overrides.
        # Its cooperative super() calls reach the model-owned sink wrappers.
        class HYV4SelectedSFAImpl(selected_impl, HYV4SFAImpl):
            pass

        return HYV4SelectedSFAImpl
