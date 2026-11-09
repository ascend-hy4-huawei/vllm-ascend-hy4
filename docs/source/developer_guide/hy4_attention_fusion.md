# HY4 attention sink and output gate fusion

The attention sink wrapper and SFA output gate use Triton for the following
measured shapes on Ascend 950 (the `FP8_OPTIMIZED` device adaptor family):

| Operation | BF16 contiguous output shape | Device kernels | Baseline / fused time |
| --- | --- | --- | --- |
| External attention sink | `[32, 8, 512]` | 10 / 1 | 20.912 / 8.456 µs |
| Elementwise sigmoid output gate | `[32, 2048]` | 2 / 1 | 4.556 / 1.755 µs |
| Elementwise sigmoid output gate | `[257, 2048]` | 2 / 1 | 6.760 / 2.848 µs |

These are three-round single-operator msprof results from 2026-11-06 using
CANN 9.2.1, torch-npu 2.10.0.post7 and Triton 3.6.0. They are not model or
four-node P/D throughput measurements. Sink fusion at T=257 was slower, so it
continues to use the original implementation. Other shapes, dtypes, layouts,
device families, unavailable Triton, and `VLLM_BATCH_INVARIANT=1` also retain
the original implementation. No additional enable flag is needed.

## Implementation and numerical contract

- `vllm_ascend/ops/triton/hy4_attention_fusion.py` contains the two kernels.
- `vllm_ascend/ops/attention_sink.py` checks the supported runtime and layouts.
- `vllm_ascend/attention/sfa_v1.py` calls the gate wrapper after `g_proj`.

Sink statistics and the sink parameter must be contiguous FP32 tensors on the
same device as the output, with one statistic per token/head and one sink per
head. The kernel retains the FP32-tiny clamp and clears rows with nonpositive
denominators even when attention output is unwritten or NaN. It allocates a
new output, as does the native sink implementation.

Both kernels round the sigmoid factor to BF16 before multiplication. The gate
updates the original attention-output storage; it does not change `g_proj`.
Sink and gate remain on their respective sides of the V-up projection.

In the original operator tests, FP32 error against an FP64 mathematical
reference was below 1e-5, and BF16 output bytes matched the native chain.
BF16 error against an unrounded FP64 mathematical reference exceeds 1e-5 in
both the native and fused implementations. Byte equivalence does not imply
that stronger mathematical accuracy guarantee.

## Validation

Run the unit tests and NPU integration tests in an installed development
environment:

```bash
pytest -q tests/ut/ops/test_attention_sink.py tests/ut/ops/test_hy4_attention_fusion.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_attention_fusion.py
```

For operator-only validation in a runtime image whose upstream vLLM version
cannot load the repository's global test patches, add
`--confcutdir=tests/ut/ops` to the first command and
`--confcutdir=tests/e2e/nightly/single_node/ops/singlecard_ops/triton` to the
second. This isolates the tests from parent `conftest.py` files and is not a
replacement for validation in the full matched development environment.

The NPU tests exercise actual wrapper dispatch, BF16 factor rounding, empty
rows, fallback paths, output aliasing, and ACL Graph replays with changed
inputs. Full-model logits/token regression and the four-node 16k/1k/16 P/D
throughput comparison require a separate model run.

## Performance reproduction

Use an idle NPU and collect baseline and dispatch separately. For example:

```bash
ASCEND_RT_VISIBLE_DEVICES=1 msprof --output=./profile_gate_baseline --task-time=on --ascendcl=on --aicpu=off \
  python3 benchmarks/benchmark_hy4_attention_fusion.py --kind gate --tokens 32 --variant baseline
ASCEND_RT_VISIBLE_DEVICES=1 msprof --output=./profile_gate_dispatch --task-time=on --ascendcl=on --aicpu=off \
  python3 benchmarks/benchmark_hy4_attention_fusion.py --kind gate --tokens 32 --variant dispatch
```

Repeat for `--kind sink` and `--tokens 257`, with distinct output directories
per round. The T257 sink dispatch intentionally benchmarks the native fallback.
Inputs are prepared before the loops. Exclude the first 10 warmup calls and
sum the complete device-kernel chain for each of the 100 measured calls.
Use at least three rounds; record device occupancy before and after each run.
Do not compare timings collected while other workloads share the NPU.
