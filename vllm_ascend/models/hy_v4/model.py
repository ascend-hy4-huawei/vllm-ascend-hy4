# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Reuse the supplied vLLM HYV4 text model and MTP with Ascend attention."""

from vllm.models.hy_v4.nvidia.model import HYV4ForCausalLM
from vllm.models.hy_v4.nvidia.mtp import HYV4MTP

from .config import validate_hyv4_config
from .quant_config import get_hyv4_quant_config


def prepare_hyv4_runtime(vllm_config):
    # Load worker patches only during construction, never during the driver's
    # lazy ModelRegistry inspection of the adapter class.
    from vllm_ascend.patch.worker.patch_hy_v4 import apply_hyv4_patches

    validate_hyv4_config(vllm_config)
    vllm_config.quant_config = get_hyv4_quant_config(vllm_config.quant_config, vllm_config.model_config.hf_config)
    apply_hyv4_patches()


class AscendHYV4ForCausalLM(HYV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        prepare_hyv4_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)


class AscendHYV4MTP(HYV4MTP):
    def __init__(self, *, vllm_config, prefix=""):
        prepare_hyv4_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def set_topk_indices_buffer(self, topk_indices_buffer):
        # The Ascend indexer writes through the SFA implementation, so it has no
        # CUDA SparseAttnIndexer/indexer_op to rebind. Keep the public proposer
        # API and target/draft buffer ownership from the supplied source.
        self.model.topk_indices_buffer = topk_indices_buffer
        for layer in self.model.layers.values():
            attention = layer.mtp_block.self_attn
            if attention.is_sparse:
                attention.topk_indices_buffer = topk_indices_buffer
