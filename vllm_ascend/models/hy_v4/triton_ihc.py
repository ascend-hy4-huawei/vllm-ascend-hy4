# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Fuse HY4 iHC pre's vector operations around its original FP32 Linear.

The projection remains a call to ``HYV4HCPreLayer.hc_fn``. In particular, we
do not replace FP32 GEMM with an HF32 GEMM or a Triton dot-product reduction.
"""

import torch
from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

_HC_MULT = 4
_HIDDEN_SIZE = 6144
_BLOCK_K = 4096
_BLOCK_D = 1024


def ihc_pre_supported(x: torch.Tensor) -> bool:
    """Select the A5/BF16 layout covered by the operator tests."""
    return (
        HAS_TRITON
        and current_platform.device_type == "npu"
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1:] == (_HC_MULT, _HIDDEN_SIZE)
        and x.is_contiguous()
        and not envs.VLLM_BATCH_INVARIANT
        and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    )


@triton.jit
def _prepare_kernel(
    x_ptr,
    flat_ptr,
    squares_ptr,
    K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + token * K + offsets, mask=offsets < K, other=0).to(tl.float32)
    tl.store(flat_ptr + token * K + offsets, x, mask=offsets < K)
    tl.store(squares_ptr + token * NUM_SPLITS + split, tl.sum(x * x, axis=0))


@triton.jit
def _finish_kernel(
    x_ptr,
    mixes_ptr,
    squares_ptr,
    scale_ptr,
    base_ptr,
    y_ptr,
    post_ptr,
    D: tl.constexpr,
    HC: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    HC_EPS: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    splits = tl.arange(0, SPLITS_BLOCK)
    squares = tl.load(squares_ptr + token * NUM_SPLITS + splits, mask=splits < NUM_SPLITS, other=0)
    inv_rms = tl.rsqrt(tl.sum(squares, axis=0) / (HC * D) + NORM_EPS)
    pre_scale = tl.load(scale_ptr)
    post_scale = tl.load(scale_ptr + 1)
    offsets = block * BLOCK_D + tl.arange(0, BLOCK_D)
    y = tl.full((BLOCK_D,), 0, tl.float32)
    for channel in tl.static_range(HC):
        # Keep hc.py's operation order: projection * inv_rms, then scale,
        # bias, sigmoid, epsilon, and finally the channel reduction.
        pre_mix = tl.load(mixes_ptr + token * (2 * HC) + channel) * inv_rms
        pre = tl.sigmoid(pre_mix * pre_scale + tl.load(base_ptr + channel)) + HC_EPS
        x = tl.load(x_ptr + (token * HC + channel) * D + offsets, mask=offsets < D, other=0).to(tl.float32)
        y += pre * x
        if block == 0:
            post_mix = tl.load(mixes_ptr + token * (2 * HC) + HC + channel) * inv_rms
            post = MAGNITUDE * tl.sigmoid(post_mix * post_scale + tl.load(base_ptr + HC + channel)) + HC_EPS
            tl.store(post_ptr + token * HC + channel, post)
    tl.store(y_ptr + token * D + offsets, y, mask=offsets < D)


def ihc_pre_prepare_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, hc, hidden = x.shape
    width = hc * hidden
    flat = torch.empty((tokens, width), dtype=torch.float32, device=x.device)
    squares = torch.empty((tokens, (width + _BLOCK_K - 1) // _BLOCK_K), dtype=torch.float32, device=x.device)
    return flat, squares


def ihc_pre_prepare(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast once for the original Linear and retain split FP32 RMS statistics."""
    flat, squares = ihc_pre_prepare_fake(x)
    if x.shape[0] > 0:
        _prepare_kernel[(x.shape[0], squares.shape[1])](
            x, flat, squares, flat.shape[1], squares.shape[1], _BLOCK_K, enable_fp_fusion=False
        )
    return flat, squares


def ihc_pre_finish_fake(
    x: torch.Tensor,
    mixes: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, hc, hidden = x.shape
    y = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    post = torch.empty((tokens, hc), dtype=torch.float32, device=x.device)
    return y, post


def ihc_pre_finish(
    x: torch.Tensor,
    mixes: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RMS, both gates and the channel reduction without large temporaries."""
    y, post = ihc_pre_finish_fake(x, mixes, squares, scale, base, magnitude, hc_eps, norm_eps)
    if x.shape[0] > 0:
        mixes = mixes.contiguous()
        _finish_kernel[(x.shape[0], triton.cdiv(x.shape[2], _BLOCK_D))](
            x,
            mixes,
            squares,
            scale,
            base,
            y,
            post,
            x.shape[2],
            x.shape[1],
            squares.shape[1],
            triton.next_power_of_2(squares.shape[1]),
            _BLOCK_D,
            magnitude,
            hc_eps,
            norm_eps,
            enable_fp_fusion=False,
        )
    return y, post


direct_register_custom_op(
    op_name="hy4_ihc_pre_prepare",
    op_func=ihc_pre_prepare,
    fake_impl=ihc_pre_prepare_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="hy4_ihc_pre_finish",
    op_func=ihc_pre_finish,
    fake_impl=ihc_pre_finish_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def ihc_post_supported(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor) -> bool:
    """Select the verified layout without inserting copies in the hot path."""
    return (
        HAS_TRITON
        and current_platform.device_type == "npu"
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == _HIDDEN_SIZE
        and residual.ndim == 3
        and residual.shape == (x.shape[0], _HC_MULT, _HIDDEN_SIZE)
        and residual.dtype == x.dtype
        and residual.device == x.device
        and post.ndim == 2
        and post.shape == (x.shape[0], _HC_MULT)
        and post.dtype == torch.float32
        and post.device == x.device
        and x.is_contiguous()
        and residual.is_contiguous()
        and post.is_contiguous()
        and not envs.VLLM_BATCH_INVARIANT
        and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    )


@triton.jit
def _post_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    output_ptr,
    D: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    offsets = block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid = offsets < D
    x = tl.load(x_ptr + token * D + offsets, mask=valid, other=0).to(tl.float32)
    for channel in tl.static_range(HC):
        gate = tl.load(post_ptr + token * HC + channel)
        address = (token * HC + channel) * D + offsets
        residual = tl.load(residual_ptr + address, mask=valid, other=0).to(tl.float32)
        # enable_fp_fusion=False preserves the original intermediate rounding.
        gated = gate * x
        output = gated + residual
        tl.store(output_ptr + address, output.to(output_ptr.dtype.element_ty), mask=valid)


def ihc_post_fake(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], _HC_MULT, x.shape[1]), dtype=x.dtype, device=x.device)


def ihc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """Apply all four gates and update the residual in one Vector kernel."""
    output = ihc_post_fake(x, residual, post)
    if x.shape[0] > 0:
        _post_kernel[(x.shape[0], triton.cdiv(x.shape[1], _BLOCK_D))](
            x, residual, post, output, x.shape[1], _HC_MULT, _BLOCK_D, enable_fp_fusion=False
        )
    return output


direct_register_custom_op(
    op_name="hy4_ihc_post",
    op_func=ihc_post,
    fake_impl=ihc_post_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
