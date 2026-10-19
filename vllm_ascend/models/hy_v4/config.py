# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Validate the execution modes implemented by the HYV4 Ascend adapter."""

import torch


def validate_hyv4_config(vllm_config):
    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        raise NotImplementedError("HYV4 on Ascend currently requires --dtype bfloat16")
    if not model_config.enforce_eager:
        raise NotImplementedError("HYV4 on Ascend currently requires --enforce-eager")
    if getattr(vllm_config.compilation_config, "cudagraph_mm_encoder", False):
        raise NotImplementedError("HYV4's CUDA encoder graph is unavailable on Ascend; disable cudagraph_mm_encoder")
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size > 1 or parallel.decode_context_parallel_size > 1:
        raise NotImplementedError("HYV4 on Ascend does not yet support PCP or DCP")
    if parallel.pipeline_parallel_size > 1:
        raise NotImplementedError("HYV4 on Ascend requires pipeline_parallel_size=1 for shared top-k ownership")
    if parallel.enable_eplb:
        raise NotImplementedError("HYV4's upstream MoE constructor does not enable EPLB; disable enable_eplb")
    if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16", "float16"):
        raise NotImplementedError("HYV4 on Ascend currently requires an unquantized MLA KV cache")
    if getattr(vllm_config.attention_config, "indexer_kv_dtype", "auto") not in ("auto", "bfloat16", "float16"):
        raise NotImplementedError("HYV4 on Ascend currently requires an unquantized indexer KV cache")
    if vllm_config.kv_transfer_config is not None:
        raise NotImplementedError("HYV4 PD disaggregation needs separate validation; omit kv_transfer_config")
    if getattr(vllm_config.quant_config, "enable_fa_quant", False):
        raise NotImplementedError("HYV4 currently requires unquantized MLA attention activations")
