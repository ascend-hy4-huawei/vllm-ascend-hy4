# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from enum import Enum
from types import SimpleNamespace

import pytest
import torch
from torch import nn


def load_quant(runtime):
    class Fp8Config:
        def __init__(self):
            self.activation_scheme = "dynamic"
            self.weight_block_size = [128, 128]
            self.ignored_layers = []
            self.packed_modules_mapping = {}
            self.ignored_layers_match_mode = "exact"
            self.quant_description = {}

        @classmethod
        def from_config(cls, config):
            result = cls()
            result.weight_block_size = config.get("weight_block_size", [128, 128])
            result.ignored_layers = config.get("ignored_layers", [])
            return result

        def get_quant_method(self, layer, prefix, tid2eid=None):
            return "base_method"

    class QuantType(Enum):
        NONE = 0
        W4A8MXFP = 6

    class NativeMXFP4:
        quant_type = QuantType.W4A8MXFP

        def __init__(self):
            self.group_size = 32

    class BF16Method:
        def __init__(self, config):
            self.config = config
            self.processed_layer = None

        def process_weights_after_loading(self, layer):
            self.processed_layer = layer

    current = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    runtime.module("vllm.config", get_current_vllm_config=lambda: current)
    runtime.module("vllm.model_executor.layers.quantization.fp8", Fp8Config=Fp8Config)
    runtime.module(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored, mapping, **kwargs: prefix in ignored,
    )
    runtime.module(
        "vllm.model_executor.utils",
        replace_parameter=lambda layer, name, tensor: layer.register_parameter(name, nn.Parameter(tensor, False)),
    )
    runtime.module("vllm_ascend.quantization.configs.fp8_config", AscendFp8Config=Fp8Config)
    runtime.module(
        "vllm_ascend.quantization.method_adapters",
        AscendFusedMoEMethod=lambda scheme, config, **kwargs: SimpleNamespace(scheme=scheme, config=config),
    )
    runtime.module(
        "vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4",
        AscendW4A8MXFPDSDynamicFusedMoEMethod=NativeMXFP4,
    )
    runtime.module("vllm_ascend.quantization.quant_type", QuantType=QuantType)
    runtime.module("vllm_ascend.quantization.utils", is_fused_moe_layer=lambda layer: hasattr(layer, "moe_config"))
    runtime.module("vllm_ascend.ops.fused_moe.routed_experts", AscendUnquantizedFusedMoEMethod=BF16Method)
    return runtime.load("hyv4_runtime_test.quant_config", "vllm_ascend/models/hy_v4/quant_config.py"), Fp8Config


@pytest.mark.parametrize("expert_dtype", ["fp8", "mxfp4"])
def test_quant_config_keeps_loader_translated_state(runtime, expert_dtype):
    quant, fp8_cls = load_quant(runtime)
    original = fp8_cls()
    original.ignored_layers = ["model.layers.0.indexer"]
    original.packed_modules_mapping = {"fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"]}
    original.loader_marker = object()
    hf_config = SimpleNamespace(quantization_config={"expert_dtype": expert_dtype, "weight_block_size": [128, 128]})
    actual = quant.get_hyv4_quant_config(original, hf_config)
    assert actual.expert_dtype == expert_dtype
    assert actual.ignored_layers is original.ignored_layers
    assert actual.packed_modules_mapping is original.packed_modules_mapping
    assert actual.loader_marker is original.loader_marker
    assert quant.get_hyv4_quant_config(actual, hf_config) is actual


@pytest.mark.parametrize("alias", [".weight_scale_inv", ".weight_scale", ".scale"])
def test_fp8_linear_scales_decode_e8m0_bytes(runtime, alias):
    quant, _ = load_quant(runtime)
    config = quant.AscendHYV4FP8Config.from_config({})
    name, scale = quant.prepare_hyv4_fp8_scale(
        config, f"model.layers.0.self_attn.q_b_proj{alias}", torch.tensor([[127, 129]], dtype=torch.uint8)
    )
    assert name == "model.layers.0.self_attn.q_b_proj.weight_scale_inv"
    assert scale.dtype == torch.float32
    torch.testing.assert_close(scale, torch.tensor([[1.0, 4.0]]))


@pytest.mark.parametrize("expert_dtype,suffix", [("fp8", "_scale_inv"), ("mxfp4", "_scale")])
@pytest.mark.parametrize("alias", ["_scale", "_scale_inv"])
def test_packed_expert_scale_names_match_ascend_parameters(runtime, expert_dtype, suffix, alias):
    quant, _ = load_quant(runtime)
    config = quant.AscendHYV4FP8Config.from_config({"expert_dtype": expert_dtype})
    name, scale = quant.prepare_hyv4_fp8_scale(
        config, f"model.layers.0.mlp.experts.gate_up_proj{alias}", torch.tensor([[127]], dtype=torch.uint8)
    )
    assert name == f"model.layers.0.mlp.experts.gate_up_proj{suffix}"
    assert scale.dtype == (torch.float8_e8m0fnu if expert_dtype == "mxfp4" else torch.float32)


def test_mtp_quant_policy_and_invalid_formats(runtime):
    quant, fp8_cls = load_quant(runtime)
    backbone = fp8_cls()
    assert quant.create_mtp_quant_config(SimpleNamespace(mtp_quant_algo="BF16"), backbone) is None
    config = SimpleNamespace(mtp_quant_algo="FP8", quantization_config={"expert_dtype": "mxfp4"})
    assert isinstance(quant.create_mtp_quant_config(config, backbone), quant.AscendHYV4FP8Config)
    with pytest.raises(ValueError, match="mtp_quant_algo"):
        quant.create_mtp_quant_config(SimpleNamespace(mtp_quant_algo="INT4"), backbone)
    with pytest.raises(ValueError, match="expert_dtype"):
        quant.AscendHYV4FP8Config.from_config({"expert_dtype": "int4"})
    with pytest.raises(ValueError, match="group_size"):
        quant.AscendHYV4FP8Config.from_config({"expert_dtype": "mxfp4", "group_size": 64})


def test_mxfp4_uses_native_scheme_and_honors_exclusions(runtime):
    quant, _ = load_quant(runtime)
    config = quant.AscendHYV4FP8Config.from_config({"expert_dtype": "mxfp4"})
    layer = SimpleNamespace(moe_config=object())
    assert isinstance(config.get_quant_method(layer, "experts").scheme, quant.HYV4MXFP4MoEMethod)
    config.ignored_layers = ["experts"]
    assert config.get_quant_method(layer, "experts") == "base_method"


def test_mxfp4_fallback_expands_both_expert_matrices_before_bf16_processing(runtime):
    quant, _ = load_quant(runtime)
    method = quant.HYV4MXFP4MoEMethod(object())
    layer = nn.Module()
    for name, rows in (("w13_weight", 4), ("w2_weight", 32)):
        layer.register_parameter(name, nn.Parameter(torch.full((2, rows, 16), 0x42, dtype=torch.uint8), False))
        layer.register_parameter(f"{name}_scale", nn.Parameter(torch.full((2, rows, 1), 128, dtype=torch.uint8), False))
    method.process_weights_after_loading(layer)
    assert layer.w13_weight.shape == (2, 4, 32)
    assert layer.w2_weight.shape == (2, 32, 32)
    for name in ("w13_weight", "w2_weight"):
        weight = getattr(layer, name)
        assert weight.dtype == torch.bfloat16
        torch.testing.assert_close(weight[..., ::2], torch.full_like(weight[..., ::2], 2.0))
        torch.testing.assert_close(weight[..., 1::2], torch.full_like(weight[..., 1::2], 4.0))
        assert not hasattr(layer, f"{name}_scale")
    assert method.quant_type == quant.QuantType.NONE
    assert method.bf16_method.processed_layer is layer
