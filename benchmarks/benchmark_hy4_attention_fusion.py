# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Profile HY4 attention fusion with msprof; see docs/source/developer_guide/hy4_attention_fusion.md."""

import argparse

import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.ops import attention_sink


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("sink", "gate"), required=True)
    parser.add_argument("--tokens", type=int, choices=(32, 257), default=32)
    parser.add_argument("--variant", choices=("baseline", "dispatch"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error("warmup and iterations must be positive")
    torch.npu.set_device(0)
    if args.variant == "dispatch":
        if not HAS_TRITON or attention_sink.envs.VLLM_BATCH_INVARIANT:
            parser.error("dispatch profiling requires Triton and non-batch-invariant mode")
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
            parser.error("dispatch profiling is verified on A5 only")
    generator = torch.Generator().manual_seed(20261106)
    if args.kind == "gate":
        # Stable repeated in-place workload; numerical tests use nonzero inputs.
        output = torch.zeros(args.tokens, 2048, dtype=torch.bfloat16, device="npu")
        gates = torch.randn(args.tokens, 2048, generator=generator).bfloat16().npu()

        def call():
            if args.variant == "baseline":
                return output.mul_(torch.sigmoid(gates))
            return attention_sink.apply_hy4_output_gate_(output, gates)
    else:
        output = torch.randn(args.tokens, 8, 512, generator=generator).bfloat16().npu()
        maximum = torch.randn(args.tokens, 8, generator=generator).npu()
        denominator = (torch.rand(args.tokens, 8, generator=generator) + 0.1).npu()
        sink = torch.randn(8, generator=generator).npu()

        def call():
            if args.variant == "baseline":
                lse = maximum + denominator.clamp_min(torch.finfo(torch.float32).tiny).log()
                factor = torch.sigmoid(lse - sink.view(1, 8))
                return torch.where((denominator > 0).unsqueeze(-1), output * factor.unsqueeze(-1).to(output.dtype), 0)
            return attention_sink.apply_attention_sink(output, maximum, denominator, sink)

    for _ in range(args.warmup):
        call()
    torch.npu.synchronize()
    for _ in range(args.iterations):
        call()
    torch.npu.synchronize()
    expected_fused = args.variant == "dispatch" and (args.kind == "gate" or args.tokens == 32)
    print(f"kind={args.kind} tokens={args.tokens} variant={args.variant} expected_fused={expected_fused}")
    print(f"Discard the first {args.warmup} calls; sum device kernel durations for each of {args.iterations} calls.")


if __name__ == "__main__":
    main()
