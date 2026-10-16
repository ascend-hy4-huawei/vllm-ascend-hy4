# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import json
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.attention_sink import apply_attention_sink


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Measure HY4 attention-sink ACLGraph replay latency.")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("iterations must be positive")
    results = []
    for tokens in (1, 16, 128):
        for heads in (8, 64):
            output = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device="npu")
            maximum = torch.randn(1, tokens, heads, device="npu")
            denominator = torch.rand_like(maximum) + 1
            sink = torch.randn(heads, device="npu")
            for _ in range(5):
                apply_attention_sink(output, maximum, denominator, sink)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                result = apply_attention_sink(output, maximum, denominator, sink)
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(args.iterations):
                graph.replay()
            torch.npu.synchronize()
            assert result.shape == output.shape
            results.append(
                {"tokens": tokens, "heads": heads, "replay_us": (time.perf_counter() - start) * 1e6 / args.iterations}
            )
    report = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
