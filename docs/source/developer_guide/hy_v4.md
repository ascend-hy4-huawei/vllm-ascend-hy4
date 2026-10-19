# HYV4 and HYV4-VL on Ascend

This adapter targets the supplied `vLLM-Hy3-preview-feature-opensource-support-hy-v4-vl.zip`
source distribution. It registers `HYV4ForCausalLM`, `HYV4MTP`, and
`HYV4VLForConditionalGeneration` in the Ascend plugin. The vLLM source distribution
must be installed separately; installing this plugin alone does not install its
HYV4-VL configuration, processor, renderer, or model implementation.

Source ZIP SHA256:

```text
0ace453a19410e52ce577b8e7f15c4cc9b1d1f86b6add236ad9ea1921321a145
```

The implementation has CPU numerical and mocked device-contract tests. No NPU or
model checkpoint was available during development. Full model loading, image/video
generation, MTP acceptance, distributed execution, memory use, and performance have
not been verified on hardware. This is an implementation for hardware validation,
not a declaration of production readiness.

## Implementation

| Component | Ascend integration |
| --- | --- |
| Text decoder, iHC, dense/shared FFN, routed MoE | Reuse the supplied vLLM implementation; iHC takes its eager PyTorch path |
| MLA projections | Preserve checkpoint parameter names and the real fused `fused_qkv_a_proj`; use Ascend MLA/SFA execution |
| Dense attention | FIA with per-head normalization statistics; include the learnable sink once across chunked context |
| Sparse attention | Ascend lightning indexer and SFA; retain sparse layers and publish/reuse the shared top-k buffer |
| Indexer RoPE | Rotate the final dimensions as interleaved pairs, matching the checkpoint layout for both Q and K |
| Output gate | Apply headwise or elementwise gating before the row-parallel output projection |
| Multimodal positions | Select frequencies from the actual T/H/W positions; pass the same frequencies to MLA and the indexer |
| Image/video tower and processing | Reuse upstream processing, placeholder layout, ViT, projector, and MRoPE position construction; encoder attention uses the Ascend custom operator |
| MTP | Reuse upstream draft blocks/loaders; bind the target buffer through the Ascend wrapper and propagate runtime `skip_topk` |
| Native block FP8 | Use the existing Ascend FP8 schemes, preserving exclusions and packed-module mappings |
| MXFP4 experts | Use native W4A8 MXFP kernels on Ascend 950; on other generations expand E2M1/E8M0 weights to the model's BF16 dtype at load time |

The MXFP4 fallback expands expert weight storage from approximately 0.5 bytes per
element to 2 bytes per element, excluding scales and temporary storage. Native
block FP8 also expands to BF16 on generations without the existing MXFP8 execution
path. Size the deployment for the resolved weights.

The worker patch changes the HYV4 attention-construction boundary and its FP8/MTP
quantization helpers. It is loaded only during HYV4 model construction. Upstream
decoder and multimodal source files are not copied into the plugin. The shared
MLA wrapper gains an optional explicit backend, and the shared indexer exposes a
Q/K rotary-layout hook; existing callers retain their default behavior.

## Execution scope

Use BF16 activations, eager execution, an unquantized MLA/indexer KV cache, and a
single pipeline stage. Ordinary tensor/expert parallel execution uses the shared
Ascend linear and MoE components, but still requires hardware validation.
Ascend 310P is rejected because this adapter uses the standard attention backend.

The adapter rejects ACL/CUDA graph execution, encoder CUDA graphs, PCP/DCP,
pipeline parallelism, EPLB, PD disaggregation, FlashComm/DSA-CP, KV-NZ, and
quantized attention/cache modes. These modes need additional implementation or
validation before enabling them. It never disables the model's sink, gate, sparse
layers, or multimodal positions to make an unsupported configuration load.

## Source and environment setup

First check the exact source distribution without importing its GPU modules:

```bash
python tools/check_hy_v4_source.py /path/to/vLLM-Hy3-preview-feature-opensource-support-hy-v4-vl.zip
```

There is a dependency mismatch to resolve in the target NPU environment: the ZIP's
build metadata declares `torch==2.13.0`, while this release fork pins
`torch==2.10.0` and `torch-npu==2.10.0.post4`. The adapter's CPU tests use PyTorch
2.10.0. They do not establish compatibility of every upstream vLLM import or
runtime operation with that NPU stack. Do not replace an NPU PyTorch installation
with the ZIP's CUDA dependencies.

For an NPU environment whose vLLM/torch-npu source compatibility has been checked,
install the Python source without building CUDA extensions or resolving CUDA
dependencies. These commands illustrate that source overlay; they do not resolve
the version mismatch above:

```bash
VLLM_TARGET_DEVICE=empty python -m pip install --no-deps --no-build-isolation -e /src/vllm-hyv4
python -m pip install --no-deps --no-build-isolation -e /src/vllm-ascend-hy4
```

Follow the repository's Ascend build prerequisites for the CANN custom operators.
Record the selected CANN, torch, torch-npu, vLLM, and plugin versions when running
the hardware tests.

## Serving

The model directory must contain compatible weights, tokenizer/processor files,
and the supplied HYV4 configuration. Adapt tensor-parallel size to available NPU
memory and the model's head count.

```bash
vllm serve /models/hyv4 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 8 \
  --max-model-len 8192
```

For a VL checkpoint, use the same command with the VL model directory. Its
architecture must be `HYV4VLForConditionalGeneration`. Keep
`cudagraph_mm_encoder=false`. To configure MTP with a compatible checkpoint, add:

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Start hardware validation with text-only BF16 execution and one draft token.
Then compare cached/uncached generation, mixed request batches, image and video
prompts, quantized checkpoints, and distributed execution against the GPU source.

## Tests

Run the independent CPU tensor/contract tests without the NPU-dependent parent
conftest:

```bash
pytest --confcutdir=tests/ut/models/hy_v4 tests/ut/models/hy_v4 -q
```

The contract tests mock the external vLLM/device boundaries while executing the
adapter's actual constructors, metadata selection, backend calls, quantization
policy, and buffer binding. The mathematical tests use real PyTorch tensors.

The following tests execute actual dense/sparse NPU attention kernels and compare
sink normalization and latent-value projection with a CPU reference. They do not
require downloaded model weights:

```bash
pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy_v4.py
```

After kernel parity, run full model loading and deterministic GPU/NPU generation
comparisons with the actual checkpoint. Those checks remain outstanding until an
NPU environment and model weights are available.
