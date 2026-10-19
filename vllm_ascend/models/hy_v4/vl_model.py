# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HYV4-VL composition with the Ascend-registered HYV4 language backbone."""

from vllm.models.hy_v4.nvidia.mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
    HYV4VLProcessingInfo,
)
from vllm.models.hy_v4.nvidia.vl_model import HYV4VLForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY

from .model import prepare_hyv4_runtime


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=HYV4VLProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class AscendHYV4VLForConditionalGeneration(HYV4VLForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        prepare_hyv4_runtime(vllm_config)
        # The upstream constructor resolves HYV4ForCausalLM through ModelRegistry.
        # MMEncoderAttention/ApplyRotaryEmb dispatch to Ascend custom operators;
        # image/video processing, sentinel layout and MRoPE positions are reused.
        super().__init__(vllm_config=vllm_config, prefix=prefix)
