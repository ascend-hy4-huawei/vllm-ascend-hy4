# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The HunYuan team.
"""HY4 VL config composition for the Ascend plugin; no vLLM source edits."""

from copy import deepcopy
from functools import partial
from pathlib import Path

from transformers import PretrainedConfig as PreTrainedConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.transformers_utils.config import HFConfigParser
from vllm.transformers_utils.configs.hy_v4 import HYV4Config


class HYV4VLVisionConfig(PreTrainedConfig):
    """Vision tower and projector configuration for HYV4 VL."""

    model_type = "hy_v4_vl_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        num_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        spatial_patch_size=1,
        temporal_patch_size=1,
        out_hidden_size=None,
        hidden_act="gelu",
        rms_norm_eps=1e-5,
        max_image_size=2048,
        interpolate_mode="bilinear",
        cat_extra_token=0,
        perceive_pre_norm=True,
        perceive_post_norm=True,
        projector_type=None,
        perceive_intermediate_size=None,
        use_image_newline_token=True,
        use_2d_rope=False,
        rope_2d_theta=10000.0,
        rope_2d_percent=1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.max_image_size = max_image_size
        self.interpolate_mode = interpolate_mode
        self.cat_extra_token = cat_extra_token
        self.perceive_pre_norm = perceive_pre_norm
        self.perceive_post_norm = perceive_post_norm
        self.projector_type = projector_type
        self.perceive_intermediate_size = perceive_intermediate_size
        self.use_image_newline_token = use_image_newline_token
        self.use_2d_rope = use_2d_rope
        self.rope_2d_theta = rope_2d_theta
        self.rope_2d_percent = rope_2d_percent


class HYV4VLConfig(PreTrainedConfig):
    """Local HYV4 vision/text composition, including flat checkpoint support."""

    model_type = "hy_v4_vl"
    architectures: list[str] | None = None
    sub_configs = {"text_config": HYV4Config, "vision_config": HYV4VLVisionConfig}
    keys_to_ignore_at_inference = ["past_key_values"]
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_start_token_id=120118,
        image_end_token_id=120119,
        image_token_id=120120,
        image_newline_token_id=120121,
        video_start_token_id=120122,
        video_end_token_id=120123,
        video_token_id=120124,
        **kwargs,
    ):
        metadata_keys = {"model_type", "architectures", "auto_map", "processor_class"}
        outer_kwargs = {key: value for key, value in kwargs.items() if key in metadata_keys}
        if isinstance(text_config, HYV4Config):
            text = text_config
        else:
            # Nested text fields take precedence; flat fields supply missing values.
            text_kwargs = {**kwargs, **(text_config or {})}
            for key in metadata_keys:
                text_kwargs.pop(key, None)
            legacy_rope = text_kwargs.pop("rope_scaling", None)
            rope = dict(legacy_rope or {})
            rope.update(text_kwargs.get("rope_parameters") or {})
            rope.setdefault("rope_type", "default")
            rope.setdefault("mrope_interleaved", True)
            rope.setdefault("mrope_section", [12, 10, 10])
            text_kwargs["rope_parameters"] = rope
            text = HYV4Config(**text_kwargs)
        super().__init__(**outer_kwargs)
        if not text.architectures:
            text.architectures = ["HYV4ForCausalLM"]
        text.ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}
        text.dynamic_mx_quant_scale_alg = 1
        self.text_config = text
        self.vision_config = (
            vision_config
            if isinstance(vision_config, HYV4VLVisionConfig)
            else HYV4VLVisionConfig(**(vision_config or {}))
        )
        if self.vision_config.out_hidden_size is None:
            self.vision_config.out_hidden_size = text.hidden_size
        if self.vision_config.out_hidden_size != text.hidden_size:
            raise ValueError("HYV4 VL projector output must match text hidden_size")
        self.vision_config.text_hidden_size = text.hidden_size
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.image_token_id = image_token_id
        self.image_newline_token_id = image_newline_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id
        self.video_token_id = video_token_id
        for key in ("ascend_vision_diagnostics",):
            if key in kwargs:
                setattr(self, key, kwargs[key])
        if "quantization_config" in kwargs:
            self.quantization_config = kwargs["quantization_config"]
        for name in (
            "dtype",
            "tie_word_embeddings",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
        ):
            setattr(self, name, getattr(text, name))
        if getattr(text, "head_dtype", None) is not None:
            self.head_dtype = text.head_dtype
        if self.architectures is None:
            self.architectures = ["HYV4VLForConditionalGeneration"]

    def __getattr__(self, name):
        text = self.__dict__.get("text_config")
        if text is not None:
            return getattr(text, name)
        raise AttributeError(name)


class HYV4ConfigParser(HFConfigParser):
    """Keep VL targets intact and expose their text config to the MTP mapper.

    Select this parser with ``--config-format hy4`` when a ``hy_v4_vl``
    checkpoint is also used as an MTP draft. vLLM propagates the target's
    config format to the draft ModelConfig before applying its HF override.
    """

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PreTrainedConfig]:
        config_dict, config = super().parse(
            model,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )
        # The reference's older checkpoint alias is a HY4 parsing concern,
        # not a rule for every model using the public FP8 configuration.
        for hf_config in (config, getattr(config, "text_config", None)):
            quantization = getattr(hf_config, "quantization_config", None)
            if isinstance(quantization, dict) and "store_dtype" not in quantization and "expert_dtype" in quantization:
                hf_config.quantization_config = {**quantization, "store_dtype": quantization["expert_dtype"]}
        override = kwargs.get("hf_overrides")
        is_draft = override is SpeculativeConfig.hf_config_override or (
            isinstance(override, partial) and override.func is SpeculativeConfig._apply_composed_hf_override
        )
        if config.model_type == "hy_v4_vl" and is_draft:
            # The override mutates its input. Keep the parsed VL config and
            # its vision/processor settings independent of the draft.
            text_config = deepcopy(config.text_config)
            if getattr(text_config, "quantization_config", None) is None:
                quantization = getattr(config, "quantization_config", None)
                if quantization is not None:
                    text_config.quantization_config = deepcopy(quantization)
            config = text_config
        return config_dict, config


def register_hy4_vl_config() -> None:
    # General-plugin registration runs before ModelConfig loads HF overrides.
    from transformers import AutoConfig
    from vllm.transformers_utils.config import _CONFIG_REGISTRY, register_config_parser

    _CONFIG_REGISTRY["hy_v4_vl"] = HYV4VLConfig
    AutoConfig.register("hy_v4_vl", HYV4VLConfig, exist_ok=True)
    register_config_parser("hy4")(HYV4ConfigParser)
