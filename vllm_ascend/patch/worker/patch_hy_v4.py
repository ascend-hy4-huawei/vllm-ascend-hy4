# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HYV4 worker-only construction hooks.

Loaded lazily by the HYV4 model entries. Upstream currently constructs its
attention directly instead of using the pluggable MLA wrapper. Replace only
that construction boundary and the CUDA FP8 quantization helpers; the decoder,
iHC, MoE, multimodal processing and weight loaders stay upstream. Retire these
assignments when HYV4 exposes platform factories for these components.
"""


def apply_hyv4_patches():
    from vllm.models.hy_v4.nvidia import model, mtp

    from vllm_ascend.models.hy_v4.attention import AscendHYV4MLAAttention
    from vllm_ascend.models.hy_v4.quant_config import create_mtp_quant_config, prepare_hyv4_fp8_scale

    model.HYV4MLAAttention = AscendHYV4MLAAttention
    model._prepare_hyv4_fp8_scale = prepare_hyv4_fp8_scale
    mtp._prepare_hyv4_fp8_scale = prepare_hyv4_fp8_scale
    mtp._create_mtp_quant_config = create_mtp_quant_config
