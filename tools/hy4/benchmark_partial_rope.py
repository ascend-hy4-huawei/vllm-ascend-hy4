# SPDX-License-Identifier: Apache-2.0
"""Compare the HY4 indexer tail RoPE chains; supports running under msprof.

Example: python tools/hy4/benchmark_partial_rope.py --variant partial --heads 32
Run each variant separately under msprof to compare device kernels. Event times
include launch gaps and must not be equated with sums of msprof kernel times.
"""

import argparse
import json

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.rope import rope_forward_triton_siso, rope_partial_inplace
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("original", "partial"), required=True)
    parser.add_argument("--heads", type=int, choices=(1, 32), default=32)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if args.tokens <= 0 or args.iterations <= 0:
        parser.error("tokens and iterations must be positive")
    torch.npu.set_device(args.device)
    init_device_properties_triton()
    torch.manual_seed(1103)
    x = torch.randn(args.tokens, args.heads, 128, device=args.device, dtype=torch.bfloat16)
    phase = torch.randn(args.tokens, 32, device=args.device)
    cos, sin = (table.to(torch.bfloat16) for table in (phase.cos(), phase.sin()))

    def run():
        if args.variant == "partial":
            return rope_partial_inplace(x, cos, sin, rope_dim=64, rope_offset=64)
        tail = rope_forward_triton_siso(x[..., 64:].contiguous(), cos, sin, rope_dim=64, is_neox_style=False)
        return torch.cat((x[..., :64], tail), dim=-1)

    for _ in range(10):
        run()
    torch.npu.synchronize()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(args.iterations):
        run()
    end.record()
    torch.npu.synchronize()
    print(json.dumps({**vars(args), "event_us_per_call": start.elapsed_time(end) * 1000 / args.iterations}))


if __name__ == "__main__":
    main()
