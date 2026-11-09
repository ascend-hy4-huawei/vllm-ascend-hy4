# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense FFN and MoE blocks for HY V4 (Ascend)."""

import torch
import torch_npu
from torch import nn
from transformers import PreTrainedConfig
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, AscendUnquantizedFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, dispose_tensor, maybe_trans_nz_with_scale

from .precision import HYV4SiluAndMul, mxfp8_silu_and_mul, silu_and_mul

logger = init_logger(__name__)


class HYV4UnquantizedExpertMethod(AscendUnquantizedFusedMoEMethod):
    """Keep MTP's unquantized experts on the same activation as CUDA."""

    def __init__(self, method: AscendUnquantizedFusedMoEMethod):
        self.__dict__.update(vars(method))

    def supports_fused_activation(self, activation) -> bool:
        return getattr(activation, "value", activation) == "silu"

    def apply_gmm1_act_quant(self, mlp_compute_input):
        hidden_states = self.apply_gmm1(mlp_compute_input)
        hidden_states = silu_and_mul(hidden_states, mlp_compute_input.swiglu_limit)
        return self.apply_act_quant(mlp_compute_input, hidden_states)


class HYV4MXFP8ExpertMethod(AscendW8A8MXFP8DynamicFusedMoEMethod):
    """Reuse expert kernels with HY4's staged activation and weight layout."""

    # Preserve the selected CUDA activation expression before the explicit
    # MXFP8 quantizer, rather than substituting a fused activation/quantizer.
    fused_activations = frozenset({"silu"})

    def __init__(self, scheme: AscendW8A8MXFP8DynamicFusedMoEMethod):
        self.__dict__.update(vars(scheme))
        self.dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(get_current_vllm_config())

    def apply_gmm1_act_quant(self, mlp_compute_input):
        hidden_states = self.apply_gmm1(mlp_compute_input)
        hidden_states = mxfp8_silu_and_mul(hidden_states, mlp_compute_input.swiglu_limit)
        return self.apply_act_quant(mlp_compute_input, hidden_states)

    def apply_act_quant(self, mlp_compute_input, hidden_states):
        hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=self.act_quant_type,
            scale_alg=self.dynamic_mx_quant_scale_alg,
        )
        return hidden_states, maybe_normalize_mxfp_scale_layout(dynamic_scale)

    def process_weights_after_loading(self, layer):
        if self.dynamic_mx_quant_scale_alg == 0:
            return super().process_weights_after_loading(layer)
        if getattr(layer, "_mxfp8_transformed", False):
            return
        weight_names = ("w13_weight", "w2_weight")
        parameter_names = (*weight_names, "w13_weight_scale", "w2_weight_scale")
        if not hasattr(layer, "_mxfp8_original_shapes"):
            layer._mxfp8_original_shapes = {name: tuple(getattr(layer, name).shape) for name in parameter_names}

        # Ceil-scale HY4 uses the staged GMM path. Pack its weights directly,
        # independently of a global request to enable MegaMoe for other layers.
        if self.use_expert_weight_list:
            if not hasattr(layer, "_mxfp8_moe_parameters"):
                layer._mxfp8_moe_parameters = {name: getattr(layer, name) for name in parameter_names}
        elif not hasattr(layer, "_mxfp8_moe_buffers"):
            layer._mxfp8_moe_buffers = {}

        for weight_name in weight_names:
            scale_name = f"{weight_name}_scale"
            weight, scale = getattr(layer, weight_name), getattr(layer, scale_name)
            groups, outputs, scale_groups = scale.shape
            target_scale = scale.data.reshape(groups, outputs, scale_groups // 2, 2)
            if self.use_expert_weight_list:
                packed_weights = []
                for expert in weight.data.transpose(1, 2).contiguous().unbind(0):
                    expert = expert.clone()
                    if expert.device.type == "npu":
                        torch_npu.npu_format_cast_(expert, ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn)
                    packed_weights.append(expert)
                packed_scales = [expert.clone() for expert in target_scale.transpose(1, 2).contiguous().unbind(0)]
                self._update_expert_list(layer, f"{weight_name}_list", packed_weights)
                self._update_expert_list(layer, f"{scale_name}_list", packed_scales)
            else:
                if weight_name not in layer._mxfp8_moe_buffers:
                    layer._mxfp8_moe_buffers[weight_name] = maybe_trans_nz_with_scale(
                        weight.data, target_scale, transpose_dims=(1, 2), customize_dtype=torch.float8_e4m3fn
                    )
                else:
                    weight_buffer, scale_buffer = layer._mxfp8_moe_buffers[weight_name]
                    weight_buffer.copy_(weight.data.transpose(1, 2).contiguous())
                    scale_buffer.copy_(target_scale.transpose(1, 2).contiguous())
                weight.data, scale.data = layer._mxfp8_moe_buffers[weight_name]

        if self.use_expert_weight_list:
            for name, parameter in layer._mxfp8_moe_parameters.items():
                dispose_tensor(parameter)
                delattr(layer, name)
            torch.npu.empty_cache()
        layer._mxfp8_transformed = True


class HYV4RoutedExperts(AscendRoutedExperts):
    """Install HY4 precision before the runner caches its communication dtype."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        adapter = self.quant_method
        scheme = getattr(adapter, "quant_method", None)
        if type(scheme) is AscendW8A8MXFP8DynamicFusedMoEMethod:
            adapter.quant_method = HYV4MXFP8ExpertMethod(scheme)
        elif type(adapter) is AscendUnquantizedFusedMoEMethod:
            self.quant_method = HYV4UnquantizedExpertMethod(adapter)


class HYV4FeedForward(nn.Module):
    """Dense SwiGLU feed-forward block.

    Used both for the dense decoder layers and for the MoE shared experts.
    The routed-expert SwiGLU clamp does not apply here, matching the reference
    implementation.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported for now.")
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = HYV4SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out = self.act_fn(gate_up)
        out, _ = self.down_proj(out)
        return out


class HYV4MoEFused(nn.Module):
    """HY V4 MoE layer with optional SwiGLU clamp support.

    When ``config.swiglu_limit > 0`` the routed experts use a clamped SwiGLU::

        gate = clamp(gate, max=limit)
        up = clamp(up, -limit, limit)
        output = silu(gate) * up

    Dense layers and shared experts are NOT clamped. The clamp is forwarded to
    ``FusedMoEFactory`` as ``swiglu_limit`` so it travels through the quant
    config to every expert backend instead of mutating global state.

    NOTE: The reference implementation additionally supports HPC gate kernels,
    TPCP/MLPSP sharded shared experts and a side-stream overlap for the shared
    experts. Those depend on infrastructure that is absent here, so this port
    keeps only the standard path. TODO: restore once available.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        enable_eplb: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than the number of experts {config.num_experts}."
            )
        top_k = config.num_experts_per_tok
        intermediate_size = config.expert_hidden_dim
        router_scaling_factor = getattr(config, "router_scaling_factor", 1.0)
        vllm_config = get_current_vllm_config()
        eplb_config = vllm_config.parallel_config.eplb_config
        self.enable_eplb = enable_eplb

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts

        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.shared_experts: HYV4FeedForward | None
        if config.num_shared_experts > 0:
            self.shared_experts = HYV4FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.expert_hidden_dim * config.num_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
                reduce_results=False,
            )
        else:
            self.shared_experts = None

        self.expert_bias = nn.Parameter(torch.empty(config.num_experts, dtype=torch.float32))

        raw_swiglu_limit = getattr(config, "swiglu_limit", 0)
        use_swiglu_clamp = bool(raw_swiglu_limit) and float(raw_swiglu_limit) > 0
        moe_swiglu_limit = float(raw_swiglu_limit) if use_swiglu_clamp else None

        self.experts = FusedMoEFactory(
            num_experts=self.n_routed_experts,
            top_k=top_k,
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size,
            renormalize=config.route_norm,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            scoring_func="sigmoid",
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=router_scaling_factor,
            e_score_correction_bias=self.expert_bias,
            shared_experts=self.shared_experts,
            swiglu_limit=moe_swiglu_limit,
            routed_experts_cls=HYV4RoutedExperts,
        )
        self.prefix = prefix
        if use_swiglu_clamp:
            logger.debug_once(
                "HYV4MoEFused: swiglu_limit=%.1f enabled for routed experts",
                moe_swiglu_limit,
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)

        # router_logits: (num_tokens, n_experts); the gate stores fp32 weights
        # and emits fp32 logits, so no explicit upcast is needed here.
        router_logits, _ = self.gate(hidden_states)

        moe_comm_type = _EXTRA_CTX.moe_comm_type
        if moe_comm_type == MoECommType.FUSED_MC2:
            # Monolithic MC2 owns its activation and bypasses the model's
            # rounding hook. Keep MC2 dispatch/combine with a staged MLP.
            moe_comm_method = _EXTRA_CTX.moe_comm_method
            _EXTRA_CTX.moe_comm_type = MoECommType.MC2
            try:
                final_hidden_states = self.experts(hidden_states=hidden_states, router_logits=router_logits)
            finally:
                _EXTRA_CTX.moe_comm_type = moe_comm_type
                _EXTRA_CTX.moe_comm_method = moe_comm_method
        else:
            final_hidden_states = self.experts(hidden_states=hidden_states, router_logits=router_logits)
        return final_hidden_states.view(orig_shape)
