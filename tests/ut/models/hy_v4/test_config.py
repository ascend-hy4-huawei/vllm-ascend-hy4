# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("hyv4_config_under_test", ROOT / "vllm_ascend/models/hy_v4/config.py")
config_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(config_module)


def make_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=False),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            enable_eplb=False,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto"),
        kv_transfer_config=None,
        quant_config=None,
    )


def test_eager_unquantized_configuration_is_accepted():
    config_module.validate_hyv4_config(make_config())


@pytest.mark.parametrize(
    "group,key,value,match",
    [
        ("model_config", "dtype", torch.float16, "dtype bfloat16"),
        ("model_config", "enforce_eager", False, "enforce-eager"),
        ("compilation_config", "cudagraph_mm_encoder", True, "encoder graph"),
        ("parallel_config", "prefill_context_parallel_size", 2, "PCP or DCP"),
        ("parallel_config", "decode_context_parallel_size", 2, "PCP or DCP"),
        ("parallel_config", "pipeline_parallel_size", 2, "shared top-k"),
        ("parallel_config", "enable_eplb", True, "EPLB"),
        ("cache_config", "cache_dtype", "fp8", "MLA KV cache"),
        ("attention_config", "indexer_kv_dtype", "int8", "indexer KV cache"),
    ],
)
def test_unsupported_modes_fail_before_model_construction(group, key, value, match):
    config = make_config()
    setattr(getattr(config, group), key, value)
    with pytest.raises(NotImplementedError, match=match):
        config_module.validate_hyv4_config(config)


def test_pd_and_quantized_attention_fail_explicitly():
    config = make_config()
    config.kv_transfer_config = object()
    with pytest.raises(NotImplementedError, match="PD disaggregation"):
        config_module.validate_hyv4_config(config)
    config.kv_transfer_config = None
    config.quant_config = SimpleNamespace(enable_fa_quant=True)
    with pytest.raises(NotImplementedError, match="attention activations"):
        config_module.validate_hyv4_config(config)
