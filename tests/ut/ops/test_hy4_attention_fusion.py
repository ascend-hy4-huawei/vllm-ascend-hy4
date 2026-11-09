# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily
from vllm_ascend.ops import attention_sink


@pytest.mark.parametrize("tokens", [0, 32, 33, 257])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_cpu_fallback_preserves_values_and_storage(monkeypatch, tokens, dtype):
    monkeypatch.setattr(attention_sink, "HAS_TRITON", True)
    monkeypatch.setattr(attention_sink.envs, "VLLM_BATCH_INVARIANT", False)
    fused = Mock(side_effect=AssertionError("CPU tensors must not launch Triton"))
    monkeypatch.setattr(attention_sink, "gate_fused_", fused, raising=False)
    generator = torch.Generator().manual_seed(17)
    output = torch.randn(tokens, 2048, generator=generator).to(dtype)
    gates = torch.randn(tokens, 2048, generator=generator).to(dtype)
    expected = output * torch.sigmoid(gates)
    actual = attention_sink.apply_hy4_output_gate_(output, gates)
    assert actual is output
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    fused.assert_not_called()


def test_gate_fallback_preserves_broadcast_and_strided_behavior():
    output = torch.randn(32, 4096, dtype=torch.bfloat16)[..., ::2]
    gates = torch.randn(1, 2048, dtype=torch.bfloat16)
    expected = output * torch.sigmoid(gates)
    actual = attention_sink.apply_hy4_output_gate_(output, gates)
    assert actual is output
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["enabled", "no_triton", "batch_invariant", "other_hardware", "unmeasured_shape"])
@pytest.mark.parametrize("kind", ["sink", "gate"])
def test_runtime_dispatch(monkeypatch, mode, kind):
    monkeypatch.setattr(attention_sink, "HAS_TRITON", mode != "no_triton")
    monkeypatch.setattr(attention_sink.envs, "VLLM_BATCH_INVARIANT", mode == "batch_invariant")
    family = DeviceAdaptorFamily.STANDARD if mode == "other_hardware" else DeviceAdaptorFamily.FP8_OPTIMIZED
    monkeypatch.setattr(
        attention_sink, "get_current_hardware_profile", lambda: SimpleNamespace(device_adaptor_family=family)
    )
    fused = Mock()
    monkeypatch.setattr(attention_sink, "sink_fused", fused, raising=False)
    monkeypatch.setattr(attention_sink, "gate_fused_", fused, raising=False)
    tokens = 33 if mode == "unmeasured_shape" else 32
    if kind == "sink":
        # Runtime dispatch is isolated from the separately tested layout check.
        monkeypatch.setattr(attention_sink, "supported_sink", lambda *args: True, raising=False)
        output = torch.ones(tokens, 8, 512, dtype=torch.bfloat16)
        maximum = torch.zeros(tokens, 8)
        denominator = torch.ones_like(maximum)
        result = attention_sink.apply_attention_sink(output, maximum, denominator, torch.zeros(8))
        if mode != "enabled":
            torch.testing.assert_close(result, output * 0.5, atol=0, rtol=0)
    else:
        output = Mock(shape=(tokens, 2048), dtype=torch.bfloat16, device=SimpleNamespace(type="npu"))
        output.is_contiguous.return_value = True
        gates = Mock(shape=output.shape, dtype=output.dtype, device=output.device)
        gates.is_contiguous.return_value = True
        monkeypatch.setattr(attention_sink.torch, "sigmoid", Mock())
        result = attention_sink.apply_hy4_output_gate_(output, gates)
        assert output.mul_.call_count == int(mode != "enabled")
    assert fused.call_count == int(mode == "enabled")
    if mode == "enabled":
        assert result is fused.return_value


@pytest.mark.parametrize(
    "mode",
    [
        "valid",
        "cpu",
        "strided_output",
        "output_fp16",
        "short_max",
        "short_sum",
        "short_sink",
        "stats_bf16",
        "strided_stats",
        "other_device",
    ],
)
def test_sink_layout_validation(mode):
    pytest.importorskip("triton")
    from vllm_ascend.ops.triton.hy4_attention_fusion import supported_sink

    device = SimpleNamespace(type="cpu" if mode == "cpu" else "npu", index=0)
    output = SimpleNamespace(
        device=device,
        shape=(32, 8, 512),
        ndim=3,
        dtype=torch.float16 if mode == "output_fp16" else torch.bfloat16,
        is_contiguous=lambda: mode != "strided_output",
    )

    def stats(size, name):
        return SimpleNamespace(
            device=SimpleNamespace(type="npu", index=1) if mode == "other_device" else device,
            dtype=torch.bfloat16 if mode == "stats_bf16" else torch.float32,
            numel=lambda: size - 1 if mode == f"short_{name}" else size,
            is_contiguous=lambda: mode != "strided_stats",
        )

    assert supported_sink(output, stats(256, "max"), stats(256, "sum"), stats(8, "sink")) == (mode == "valid")
