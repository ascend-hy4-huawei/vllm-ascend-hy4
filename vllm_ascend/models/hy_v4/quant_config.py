# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HYV4 FP8 linears and FP8/MXFP4 expert checkpoint policy on Ascend."""

import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.quantization.configs.fp8_config import AscendFp8Config
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDSDynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import is_fused_moe_layer
from vllm_ascend.utils import is_950

from .ops import resolve_mxfp4


class HYV4MXFP4MoEMethod(AscendW4A8MXFPDSDynamicFusedMoEMethod):
    """Use native A5 kernels or resolve the published MXFP4 experts to BF16."""

    def __init__(self, moe_config):
        super().__init__()
        self.moe_config = moe_config
        self.model_dtype = get_current_vllm_config().model_config.dtype
        self.use_native_mxfp4 = is_950()
        self._bf16_method = None

    @property
    def bf16_method(self):
        if self._bf16_method is None:
            from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

            self._bf16_method = AscendUnquantizedFusedMoEMethod(self.moe_config)
        return self._bf16_method

    def process_weights_after_loading(self, layer):
        if self.use_native_mxfp4:
            return super().process_weights_after_loading(layer)
        for name in ("w13_weight", "w2_weight"):
            packed = getattr(layer, name)
            scale_name = f"{name}_scale"
            scales = getattr(layer, scale_name)
            resolved = torch.empty(
                *packed.shape[:-1],
                packed.shape[-1] * 2,
                dtype=self.model_dtype,
                device=packed.device,
            )
            for expert in range(packed.shape[0]):
                resolved[expert] = resolve_mxfp4(packed[expert], scales[expert], self.model_dtype)
            replace_parameter(layer, name, resolved)
            delattr(layer, scale_name)
        self.quant_type = QuantType.NONE
        self.bf16_method.process_weights_after_loading(layer)

    def apply(self, *args, **kwargs):
        if self.use_native_mxfp4:
            return super().apply(*args, **kwargs)
        return self.bf16_method.apply(*args, **kwargs)

    def get_eplb_weight_views(self, layer):
        if self.use_native_mxfp4:
            return super().get_eplb_weight_views(layer)
        return self.bf16_method.get_eplb_weight_views(layer)


class AscendHYV4FP8Config(AscendFp8Config):
    @classmethod
    def from_config(cls, config):
        result = super().from_config(config)
        result.expert_dtype = config.get("expert_dtype") or "fp8"
        if result.expert_dtype not in ("fp8", "mxfp4"):
            raise ValueError(f"Unsupported HYV4 expert_dtype={result.expert_dtype!r}")
        if result.expert_dtype == "mxfp4" and config.get("group_size", 32) != 32:
            raise ValueError("HYV4 MXFP4 experts require group_size=32")
        result.quant_description = {"group_size": 32}
        return result

    def get_quant_method(self, layer, prefix, tid2eid=None):
        if self.expert_dtype == "mxfp4" and is_fused_moe_layer(layer):
            skipped = is_layer_skipped(
                prefix,
                self.ignored_layers,
                self.packed_modules_mapping,
                match_mode=self.ignored_layers_match_mode,
            )
            if not skipped:
                return AscendFusedMoEMethod(HYV4MXFP4MoEMethod(layer.moe_config), layer.moe_config, tid2eid=tid2eid)
        return super().get_quant_method(layer, prefix, tid2eid)


def get_hyv4_quant_config(quant_config, hf_config):
    if not isinstance(quant_config, Fp8Config) or isinstance(quant_config, AscendHYV4FP8Config):
        return quant_config
    text = getattr(hf_config, "text_config", hf_config)
    config = getattr(hf_config, "quantization_config", None) or getattr(text, "quantization_config", None) or {}
    result = AscendHYV4FP8Config.from_config({**config, "activation_scheme": quant_config.activation_scheme})
    expert_dtype = result.expert_dtype
    result.__dict__.update(vars(quant_config))
    result.expert_dtype = expert_dtype
    result.quant_description = {**getattr(quant_config, "quant_description", {}), "group_size": 32}
    return result


def create_mtp_quant_config(hf_config, backbone_quant_config=None):
    algo = (getattr(hf_config, "mtp_quant_algo", None) or "NONE").upper()
    if algo in ("BF16", "FP16"):
        return None
    if algo == "FP8":
        config = getattr(hf_config, "quantization_config", None) or {}
        return AscendHYV4FP8Config.from_config({**config, "activation_scheme": "dynamic"})
    if algo != "NONE":
        raise ValueError(f"Unsupported HYV4 mtp_quant_algo={algo!r}")
    return get_hyv4_quant_config(backbone_quant_config, hf_config)


def prepare_hyv4_fp8_scale(quant_config, name, weight):
    if not isinstance(quant_config, AscendHYV4FP8Config):
        return name, weight
    is_expert = ".mlp.experts." in name
    mxfp4 = is_expert and quant_config.expert_dtype == "mxfp4"
    suffix = "_scale" if mxfp4 else "_scale_inv"
    for alias in (".weight_scale_inv", ".weight_scale", ".scale"):
        if name.endswith(alias):
            name = name[: -len(alias)] + ".weight" + suffix
            break
    else:
        for alias in ("_proj_scale_inv", "_proj_scale"):
            if is_expert and name.endswith(alias):
                name = name[: -len(alias)] + "_proj" + suffix
                break
        else:
            return name, weight
    if weight.dtype == torch.uint8:
        weight = weight.view(torch.float8_e8m0fnu)
    # Native FP8 schemes allocate float32 scales. MXFP4 keeps the exact E8M0 bytes.
    return name, weight if mxfp4 else weight.float()
