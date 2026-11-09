# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from unittest.mock import Mock

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.ops import attention_sink

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is required")


@pytest.fixture(autouse=True)
def verified_hardware(monkeypatch):
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        pytest.skip("HY4 attention fusion is verified on A5 only")
    monkeypatch.setattr(attention_sink.envs, "VLLM_BATCH_INVARIANT", False)


def _inputs(kind, tokens, seed):
    generator = torch.Generator().manual_seed(seed)
    if kind == "gate":
        output = torch.randn(tokens, 2048, generator=generator).bfloat16()
        gates = (torch.randn(tokens, 2048, generator=generator) * 8).bfloat16()
        gates.view(-1)[:5] = torch.tensor([-1000, -20, 0, 20, 1000], dtype=torch.bfloat16)
        return [output.npu(), gates.npu()]
    output = torch.randn(tokens, 8, 512, generator=generator).bfloat16()
    maximum = torch.randn(1, tokens, 8, generator=generator) * 8
    denominator = torch.rand(1, tokens, 8, generator=generator) * 10
    sink = torch.linspace(-10, 10, 8)
    # Empty/padded rows can contain unwritten attention output. Also exercise
    # clamping below FP32 tiny, negative denominators and saturated sigmoid.
    denominator.view(-1)[:4] = torch.tensor([0, -1, 1e-40, 1e-30])
    maximum.view(-1)[:4] = torch.tensor([-float("inf"), 0, -1000, 1000])
    output[0, :2] = float("nan")
    return [value.npu() for value in (output, maximum, denominator, sink)]


def _reference(kind, args):
    output = args[0]
    if kind == "gate":
        return output * torch.sigmoid(args[1])
    tokens, heads = output.shape[:2]
    maximum, denominator, sink = [value.float() for value in args[1:]]
    maximum, denominator = maximum.reshape(tokens, heads), denominator.reshape(tokens, heads)
    lse = maximum + denominator.clamp_min(torch.finfo(torch.float32).tiny).log()
    factor = torch.sigmoid(lse - sink.view(1, heads)).to(output.dtype)
    return torch.where((denominator > 0).unsqueeze(-1), output * factor.unsqueeze(-1), 0)


def _apply(kind, args):
    if kind == "sink":
        return attention_sink.apply_attention_sink(*args)
    return attention_sink.apply_hy4_output_gate_(*args)


def _assert_bytes_equal(actual, expected):
    torch.testing.assert_close(
        actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8), atol=0, rtol=0
    )


@pytest.mark.parametrize("kind,tokens", [("sink", 32), ("sink", 257), ("gate", 32), ("gate", 257)])
@pytest.mark.parametrize("seed", [17, 104729, 20261106])
@torch.inference_mode()
def test_dispatch_and_bf16_rounding(monkeypatch, kind, tokens, seed):
    args = _inputs(kind, tokens, seed)
    expected = _reference(kind, args)
    name = "sink_fused" if kind == "sink" else "gate_fused_"
    spy = Mock(wraps=getattr(attention_sink, name))
    monkeypatch.setattr(attention_sink, name, spy)
    actual = _apply(kind, args)
    assert spy.call_count == int(kind == "gate" or tokens == 32)
    _assert_bytes_equal(actual, expected)
    if kind == "gate":
        assert actual is args[0]
    else:
        assert actual.data_ptr() != args[0].data_ptr()


@pytest.mark.parametrize("kind", ["sink", "gate"])
@pytest.mark.parametrize("mode", ["fp32", "strided", "batch_invariant", "no_triton", "unmeasured_shape"])
@torch.inference_mode()
def test_fallback_on_npu(monkeypatch, kind, mode):
    args = _inputs(kind, 33 if mode == "unmeasured_shape" else 32, 41)
    if mode == "fp32":
        args = [value.float() for value in args]
    if mode == "strided":
        shape = (*args[0].shape[:-1], args[0].shape[-1] * 2)
        backing = torch.empty(shape, device="npu", dtype=args[0].dtype)
        args[0] = backing[..., ::2].copy_(args[0])
    monkeypatch.setattr(attention_sink.envs, "VLLM_BATCH_INVARIANT", mode == "batch_invariant")
    monkeypatch.setattr(attention_sink, "HAS_TRITON", mode != "no_triton")
    spy = Mock(side_effect=AssertionError("Unsupported input must use the native path"))
    monkeypatch.setattr(attention_sink, "sink_fused", spy)
    monkeypatch.setattr(attention_sink, "gate_fused_", spy)
    expected = _reference(kind, args)
    actual = _apply(kind, args)
    _assert_bytes_equal(actual, expected)
    spy.assert_not_called()
    if kind == "gate":
        assert actual is args[0]


@pytest.mark.parametrize("kind,tokens", [("sink", 32), ("gate", 32), ("gate", 257)])
@torch.inference_mode()
def test_acl_graph_with_changed_inputs(kind, tokens):
    args = _inputs(kind, tokens, 31)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            _apply(kind, args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = _apply(kind, args)
    for seed in (37, 41, 53):
        updated = _inputs(kind, tokens, seed)
        expected = _reference(kind, updated)
        for target, source in zip(args, updated):
            target.copy_(source)
        torch.npu.synchronize()
        graph.replay()
        _assert_bytes_equal(actual, expected)
    if kind == "gate":
        assert actual.data_ptr() == args[0].data_ptr()
