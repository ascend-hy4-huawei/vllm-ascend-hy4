# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
"""HY4 packed vision execution through EncoderAclGraphManager.

The upstream protocol retains its cudagraph names on Ascend. Patch embedding
and the per-item merger stay eager; the packed transformer runs in an ACL graph.
Image and video share a single budget axis supported by the Ascend manager.
"""

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .processing import HYV4VLProcessingInfo
from .processor import vision_token_count

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.multimodal import MultiModalConfig

    from .config import HYV4VLConfig
    from .vision import HYV4VisionTransformer

# Merge cells charged per video frame. This bounds the number of frame
# endpoints required by each captured budget, independently of patch count.
_FRAME_CHARGE = 16
_MIN_TOKEN_BUDGET = 64


class HYV4VLEncoderCudaGraphMixin:
    """``SupportsEncoderCudaGraph`` for ``HYV4VLForConditionalGeneration``.

    Expects ``self.visual``/``self.config``/``self.model_config`` from the
    host model.
    """

    supports_encoder_cudagraph: ClassVar[Literal[True]] = True

    # Provided by the host model; declared here so mixin methods type-check.
    visual: "HYV4VisionTransformer | None"
    config: "HYV4VLConfig"
    model_config: "ModelConfig"
    multimodal_config: "MultiModalConfig | None"

    @property
    def _encoder_cg_pad_totals(self) -> dict[int, int]:
        """Row count of each captured buffer set, keyed by cu_seqlens ptr."""
        totals = self.__dict__.get("_encoder_cg_pad_totals_dict")
        if totals is None:
            totals = {}
            self.__dict__["_encoder_cg_pad_totals_dict"] = totals
        return totals

    # -- helpers --

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        if "image_grid_thw" in mm_kwargs:
            return "image"
        if "video_grid_thw" in mm_kwargs:
            return "video"
        raise ValueError("HYV4 encoder ACL graph inputs need a grid_thw key")

    @staticmethod
    def _get_grid_list(mm_kwargs: dict[str, Any], key: str) -> list[list[int]]:
        grid = mm_kwargs[key]
        if isinstance(grid, torch.Tensor):
            grid = grid.tolist()
        return [[int(v) for v in row] for row in grid]

    def _get_pixel_values(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        return mm_kwargs[self._pixel_key(self.get_input_modality(mm_kwargs))]

    @staticmethod
    def _pixel_key(modality: str) -> str:
        return "pixel_values" if modality == "image" else "pixel_values_videos"

    # -- SupportsEncoderCudaGraph protocol --

    def get_max_frames_per_video(self) -> int:
        info = MULTIMODAL_REGISTRY.get_processing_info(self.model_config)
        assert isinstance(info, HYV4VLProcessingInfo)
        return info.get_max_frames_per_video()

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        if self.visual is None:
            raise ValueError(
                "cudagraph_mm_encoder requires the HYV4 vision tower, but it "
                "was stubbed out because both image and video limits are 0. "
                "Disable cudagraph_mm_encoder."
            )
        pad_totals = self._encoder_cg_pad_totals

        def pad_cu_seqlens(dst: torch.Tensor, src: torch.Tensor) -> None:
            # Varlen attention requires cu_seqlens[-1] to equal the number of
            # rows actually passed in. The captured buffers are sized for the
            # full token budget, so a smaller real batch is completed with one
            # trailing padding sequence; declaring fewer rows than the buffer
            # holds would leave the attention kernel with an incomplete batch.
            total = pad_totals.get(dst.data_ptr())
            if total is None:
                raise RuntimeError(
                    "cu_seqlens replay buffer was not registered at capture "
                    "time; the manager must replay into the capture-time "
                    "buffers."
                )
            if src.shape[0] >= dst.shape[0]:
                raise ValueError("HY4 encoder replay exceeds the captured frame slots (including padding).")
            n = src.shape[0]
            dst[:n].copy_(src[:n])
            dst[n:] = total

        buffer_keys = ["patches", "pos_embeds"]
        if self.visual.rotary_pos_emb is not None:
            buffer_keys += ["rope_cos", "rope_sin"]
        buffer_keys += ["cu_seqlens", "max_seqlen"]

        # EncoderAclGraphManager supports one default budget axis. Use the
        # video-capable slot bound for both image and video batches.
        return EncoderCudaGraphConfig(
            modalities=["image", "video"],
            buffer_keys=buffer_keys,
            out_hidden_size=self.config.text_config.hidden_size,
            padding_logics={"cu_seqlens": pad_cu_seqlens},
            max_frames_per_video=self.get_max_frames_per_video(),
            capture_axes=(),
        )

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: "VllmConfig",
    ) -> tuple[int, int]:
        # Budgets are in patches. Min: comfortably above one smallest image
        # (and >= the auto-inferred max_batch_size = 64 via the manager's
        # max_batch_size <= min_budget invariant). Max: one batched-prefill
        # worth of vision tokens, converted to patches.
        vision = self.config.vision_config
        patches_per_token = vision.temporal_patch_size * vision.spatial_merge_size**2 * vision.spatial_patch_size**2
        min_budget = _MIN_TOKEN_BUDGET
        max_budget = (
            min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.model_config.max_model_len,
            )
            * patches_per_token
        )
        return (min_budget, max_budget)

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        modality = self.get_input_modality(mm_kwargs)
        vision = self.config.vision_config
        eff_merge = vision.spatial_merge_size * vision.spatial_patch_size
        specs = []
        for grid in self._get_grid_list(mm_kwargs, f"{modality}_grid_thw"):
            t, h, w = grid
            patches = t * h * w
            path_tokens = patches
            if modality == "video":
                # Charge frames against the budget so the packer splits
                # frame-heavy batches; captured video graphs carry
                # budget // (_FRAME_CHARGE * eff_merge**2) cu_seqlens slots.
                path_tokens = max(patches, _FRAME_CHARGE * eff_merge * eff_merge * t)
            specs.append(
                EncoderItemSpec(
                    input_size=patches,
                    output_tokens=vision_token_count(grid, vision, modality),
                    path_output_tokens={"default": path_tokens},
                )
            )
        return specs

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        modality = self.get_input_modality(mm_kwargs)
        grid_key = f"{modality}_grid_thw"
        grids = self._get_grid_list(mm_kwargs, grid_key)
        pixel_values = self._get_pixel_values(mm_kwargs)

        if len(indices) == 0:
            return {
                self._pixel_key(modality): pixel_values[:0],
                grid_key: torch.zeros((0, 3), dtype=torch.int64),
            }

        cum_patches = [0]
        for t, h, w in grids:
            cum_patches.append(cum_patches[-1] + t * h * w)

        return {
            self._pixel_key(modality): torch.cat([pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]),
            grid_key: torch.tensor([grids[i] for i in indices], dtype=torch.int64),
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        if self.visual is None:
            raise RuntimeError(
                "cudagraph_mm_encoder requires the HYV4 vision tower, but it "
                "was stubbed out because the image/video limits are 0. "
                "Disable cudagraph_mm_encoder."
            )

        visual = self.visual
        vision = self.config.vision_config
        eff_merge = vision.spatial_merge_size * vision.spatial_patch_size
        patches_per_cell = eff_merge**2

        # Replay buffers are global and flat: the dummy grids only fix buffer
        # *sizes*, their per-item layout is irrelevant at replay. Size them
        # tightly against the worst-case replay batch of `token_budget`
        # patches and at most `max_batch_size` items, with every dummy frame
        # grid small enough for the position-embedding / 2D-RoPE tables
        # (both sized position_edge).
        side = visual.embeddings.position_edge // eff_merge
        if side < 1:
            raise ValueError(
                f"HYV4 vision position table (edge "
                f"{visual.embeddings.position_edge}) is smaller than one "
                f"merge cell ({eff_merge}); cannot capture encoder ACL graphs."
            )
        patches_per_frame_cap = side * side * patches_per_cell

        axis = axis_keys[0] if axis_keys else None
        if axis == "image" or (axis is None and max_frames_per_batch == 0):
            # One frame per dummy item; add dummy items until each stays
            # within the position-table capacity.
            n_items = max(max_batch_size, -(-token_budget // patches_per_frame_cap))
            t_per_item = [1] * n_items
            cells = -(-token_budget // (n_items * patches_per_cell))
        else:
            # Video-capable graph (the default when no capture axes are set).
            # The frame charge in the item specs bounds replay frames to
            # budget // (_FRAME_CHARGE * patches_per_cell).
            frames = max(
                max_batch_size,
                -(-token_budget // (_FRAME_CHARGE * patches_per_cell)),
                -(-token_budget // patches_per_frame_cap),
            )
            cells = -(-token_budget // (frames * patches_per_cell))
            base, rem = divmod(frames, max_batch_size)
            t_per_item = [base + (1 if i < rem else 0) for i in range(max_batch_size)]

        # Split cells into rows/cols that fit the position/RoPE tables.
        if cells <= side:
            rows, cols = 1, cells
        else:
            cols = side
            rows = -(-cells // side)
            assert rows <= side, "cells is capped by side**2 by construction"

        grids = [[t, rows * eff_merge, cols * eff_merge] for t in t_per_item]
        total_patches = sum(t_per_item) * rows * cols * patches_per_cell

        # max_seqlen is baked into the graph at capture time; cover the worst
        # replay case (one item's frame filling the whole budget) as well as
        # the dummy frame length.
        max_seqlen_override = max(token_budget, cells * patches_per_cell)
        metadata = visual.prepare_encoder_cudagraph_metadata(
            grids,
            device=device,
            max_seqlen_override=max_seqlen_override,
        )

        # Spare cu_seqlens slot lets replay append a padding sequence that
        # covers the rows a smaller real batch does not fill.
        real_cu = metadata.pop("cu_seqlens")
        assert real_cu is not None
        cu_seqlens = torch.full((real_cu.numel() + 1,), total_patches, dtype=torch.int32, device=device)
        cu_seqlens[: real_cu.numel()] = real_cu
        self._encoder_cg_pad_totals[cu_seqlens.data_ptr()] = total_patches

        # The buffer holds embedded patches. Keep convolution on the real
        # item shapes so padding cannot change its operator selection.
        patches = torch.zeros(
            total_patches,
            vision.hidden_size,
            device=device,
            dtype=dtype,
        )

        values: dict[str, torch.Tensor] = {"patches": patches}
        values.update({k: v for k, v in metadata.items() if v is not None})
        values["cu_seqlens"] = cu_seqlens
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        modality = self.get_input_modality(mm_kwargs)
        grids = self._get_grid_list(mm_kwargs, f"{modality}_grid_thw")
        pixel_values = self._get_pixel_values(mm_kwargs)

        assert self.visual is not None
        # Match the eager normalization and patch convolution on real rows.
        patches = self.visual.embeddings._patch_conv(
            self.visual.input_norm(pixel_values.to(device=self.visual.device, dtype=self.visual.dtype))
        ).squeeze(0)
        # Unpadded: the manager zero-pads the other buffers, and
        # pad_cu_seqlens appends the padding sequence covering the tail rows.
        metadata = self.visual.prepare_encoder_cudagraph_metadata(
            grids,
            device=pixel_values.device,
        )
        values: dict[str, torch.Tensor | None] = {"patches": patches}
        values.update(metadata)
        return EncoderCudaGraphReplayBuffers(values=values)

    def encoder_cudagraph_forward(
        self,
        inputs: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        assert self.visual is not None
        return self.visual.forward_packed(
            inputs["patches"],
            inputs["pos_embeds"],
            inputs.get("rope_cos"),
            inputs.get("rope_sin"),
            inputs["cu_seqlens"],
            inputs["max_seqlen"],
        )

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        modality = self.get_input_modality(mm_kwargs)
        grids = self._get_grid_list(mm_kwargs, f"{modality}_grid_thw")
        pixel_values = self._get_pixel_values(mm_kwargs)
        assert self.visual is not None
        if not grids:
            return torch.zeros(
                (1, 0, self.config.vision_config.hidden_size),
                device=self.visual.device,
                dtype=self.visual.dtype,
            )
        return self.visual._encode(pixel_values, grids)

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not indices:
            return
        assert batch_mm_kwargs is not None
        assert self.visual is not None
        hidden = outputs["default"]
        modality = self.get_input_modality(batch_mm_kwargs)
        grids = self._get_grid_list(batch_mm_kwargs, f"{modality}_grid_thw")
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)

        # Consume the graph output on the original per-item shapes before
        # the next replay. The merger allocates independent output tensors.
        for idx, states in zip(indices, self.visual._iter_item_states(hidden, grids)):
            dest[idx] = self.visual.perceive(states)
