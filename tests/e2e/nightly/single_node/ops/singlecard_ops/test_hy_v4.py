# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""NPU kernel parity tests without a downloaded HYV4 checkpoint."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.models.hy_v4.backend import HYV4MLAImpl, HYV4SFAImpl
from vllm_ascend.utils import enable_custom_op


def _inputs(query_len):
    torch.manual_seed(13)
    heads, latent_dim, rope_dim, block_size, seq_len = 8, 512, 64, 128, 23
    query = torch.randn(query_len, heads, latent_dim, dtype=torch.bfloat16) * 0.2
    query_rope = torch.randn(query_len, heads, rope_dim, dtype=torch.bfloat16) * 0.2
    key = torch.randn(1, block_size, 1, latent_dim, dtype=torch.bfloat16) * 0.2
    key_rope = torch.randn(1, block_size, 1, rope_dim, dtype=torch.bfloat16) * 0.2
    sinks = torch.linspace(-1, 2, heads)
    return query, query_rope, key, key_rope, sinks, seq_len


def _reference(query, query_rope, key, key_rope, sinks, seq_len, scale):
    outputs = []
    prefix = seq_len - query.shape[0]
    for token in range(query.shape[0]):
        visible = prefix + token + 1
        k = key[0, :visible, 0].float()
        k_rope = key_rope[0, :visible, 0].float()
        scores = (query[token].float() @ k.T + query_rope[token].float() @ k_rope.T) * scale
        probabilities = torch.cat((scores, sinks.unsqueeze(-1)), dim=-1).softmax(-1)
        outputs.append(probabilities[:, :-1] @ k)
    return torch.stack(outputs)


@pytest.mark.parametrize("query_len", [1, 4])
def test_hyv4_sparse_sink_matches_cpu_softmax(query_len):
    enable_custom_op()
    query, query_rope, key, key_rope, sinks, seq_len = _inputs(query_len)
    scale = 192**-0.5
    expected = _reference(query, query_rope, key, key_rope, sinks, seq_len, scale)
    impl = HYV4SFAImpl.__new__(HYV4SFAImpl)
    impl.scale, impl.hyv4_sinks = scale, sinks.npu()
    metadata = SimpleNamespace(block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"))
    indices = torch.full((query_len, 1, 2048), -1, dtype=torch.int32, device="npu")
    indices[:, :, :seq_len] = torch.arange(seq_len, dtype=torch.int32, device="npu")
    actual = impl._execute_sparse_flash_attention_process(
        query.npu(),
        query_rope.npu(),
        (key.npu(), key_rope.npu()),
        indices,
        metadata,
        torch.tensor([query_len], dtype=torch.int32, device="npu"),
        torch.tensor([seq_len], dtype=torch.int32, device="npu"),
    )
    torch.testing.assert_close(actual.float().cpu(), expected, atol=0.01, rtol=0.03)


@pytest.mark.parametrize("query_len", [1, 4])
def test_hyv4_dense_decode_sink_and_value_projection_match_cpu(query_len):
    query, query_rope, key, key_rope, sinks, seq_len = _inputs(query_len)
    heads, latent_dim, value_dim, rope_dim = 8, 512, 128, 64
    scale = 192**-0.5
    up = torch.randn(heads, latent_dim, value_dim, dtype=torch.bfloat16) * 0.03
    latent = _reference(query, query_rope, key, key_rope, sinks, seq_len, scale)
    expected = torch.bmm(latent.transpose(0, 1), up.float()).transpose(0, 1).flatten(-2)
    impl = HYV4MLAImpl.__new__(HYV4MLAImpl)
    impl.num_heads = impl.num_heads_padded = heads
    impl.head_padding = 0
    impl.num_kv_heads, impl.kv_lora_rank, impl.qk_rope_head_dim = 1, latent_dim, rope_dim
    impl.v_head_dim, impl.scale, impl.hyv4_sinks, impl.W_UV = value_dim, scale, sinks.npu(), up.npu()
    result = SimpleNamespace(ql_nope=query.npu(), q_pe=query_rope.npu(), k_nope=key.npu(), k_pe=key_rope.npu())
    metadata = SimpleNamespace(
        decode=SimpleNamespace(
            block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
            actual_seq_lengths_q=[query_len],
            seq_lens_list=[seq_len],
            attn_mask=AttentionMaskBuilder("npu").get_splitfuse_attn_mask(),
        )
    )
    actual = impl._forward_decode(result, 128, metadata)
    torch.testing.assert_close(actual.float().cpu(), expected, atol=0.01, rtol=0.03)
