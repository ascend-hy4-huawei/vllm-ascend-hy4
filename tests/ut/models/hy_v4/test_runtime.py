# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise the adapters with real CPU tensors and mocked device boundaries."""

import importlib.util
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def runtime(monkeypatch):
    def module(name, **attrs):
        if "." in name:
            parent = name.rsplit(".", 1)[0]
            if parent not in modules:
                module(parent)
        result = ModuleType(name)
        result.__path__ = []
        result.__dict__.update(attrs)
        modules[name] = result
        monkeypatch.setitem(sys.modules, name, result)
        return result

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        result = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, result)
        spec.loader.exec_module(result)
        return result

    modules = {}
    module("hyv4_runtime_test")
    ops = load("hyv4_runtime_test.ops", "vllm_ascend/models/hy_v4/ops.py")

    class DenseImpl:
        def _compute_prefill_context(self, *args):
            self.context_args = args
            return args[-2:]

        def _v_up_proj(self, x):
            return torch.bmm(x, self.W_UV).transpose(0, 1).flatten(-2)

    class SparseImpl:
        def _prepare_indexer_metadata(self, indexer, attention):
            return

    class IndexerImpl(nn.Module):
        def forward(self, *args, **kwargs):
            return args, kwargs

    class PreprocessType(Enum):
        NATIVE = "native"

    device = SimpleNamespace(execute_sparse_flash_attention_process=Mock())
    torch_npu = module("torch_npu", npu_fused_infer_attention_score=Mock(), npu_lightning_indexer=Mock())
    module("vllm_ascend.attention.indexer", AscendSFAIndexerBackend=IndexerImpl)
    module("vllm_ascend.attention.mla_v1", AscendMLABackend=type("MLABackend", (), {}), AscendMLAImpl=DenseImpl)
    module("vllm_ascend.attention.sfa_v1", AscendSFABackend=type("SFABackend", (), {}), AscendSFAImpl=SparseImpl)
    module("vllm_ascend.attention.utils", PreprocessType=PreprocessType)
    module("vllm_ascend.device.device_op", DeviceOperator=device)
    hardware_family = SimpleNamespace(STANDARD="standard", COMPATIBILITY="compatibility")
    module(
        "vllm_ascend.device.hardware_profile",
        AttentionBackendFamily=hardware_family,
        get_current_hardware_profile=lambda: SimpleNamespace(attention_backend_family=hardware_family.STANDARD),
    )
    backend = load("hyv4_runtime_test.backend", "vllm_ascend/models/hy_v4/backend.py")

    class Linear(nn.Module):
        def __init__(self, input_size, output_size, *, disable_tp=False, prefix="", **kwargs):
            super().__init__()
            output_size = sum(output_size) if isinstance(output_size, list) else output_size
            if isinstance(self, ColumnLinear) and not disable_tp:
                output_size //= 2
            self.weight = nn.Parameter(torch.empty(output_size, input_size))
            self.prefix = prefix

        def forward(self, x):
            return x @ self.weight.T, None

    class ColumnLinear(Linear):
        pass

    class Norm(nn.Module):
        def __init__(self, size, eps=1e-6, dtype=None):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(size, dtype=dtype))

    class Cache(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.__dict__.update(kwargs)

    class Wrapper(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.arguments = args
            self.options = kwargs
            self.prefix = args[11]
            self.skip_topk = kwargs["skip_topk"]
            self.topk_indices_buffer = args[8].topk_indices_buffer
            impl = kwargs["attn_backend"].get_impl_cls()()
            self.mla_attn = SimpleNamespace(impl=impl, layer_name=f"{self.prefix}.attn", kv_cache=())

    def rope(head_size, **kwargs):
        result = nn.Module()
        result.register_buffer("cos_sin_cache", torch.randn(128, head_size))
        result.mrope_section = [1, 1, 0]
        result.mrope_interleaved = False
        return result

    current_context = SimpleNamespace()
    module("vllm.compilation.breakable_cudagraph", eager_break_during_capture=lambda f: f)
    module("vllm.distributed", get_tensor_model_parallel_world_size=lambda: 2)
    module("vllm.forward_context", get_forward_context=lambda: current_context)
    module("vllm.model_executor.layers.layernorm", LayerNorm=Norm, RMSNorm=Norm)
    module(
        "vllm.model_executor.layers.linear",
        ColumnParallelLinear=ColumnLinear,
        MergedColumnParallelLinear=ColumnLinear,
        ReplicatedLinear=Linear,
        RowParallelLinear=Linear,
    )
    module("vllm.model_executor.layers.mla", MLAModules=SimpleNamespace)
    module("vllm.model_executor.layers.rotary_embedding", get_rope=rope)
    module("vllm.model_executor.models.deepseek_v2", DeepseekV32IndexerCache=Cache)
    module(
        "vllm.models.hy_v4.nvidia.attention",
        _SPARSE_LAYER_TYPES=("sparse_attention",),
        compute_skip_topk_layers=lambda config: set(config.shared_layers),
    )
    module("vllm.utils.torch_utils", direct_register_custom_op=lambda **kwargs: None)
    module("vllm_ascend.ops.mla", AscendMultiHeadLatentAttention=Wrapper)
    module("vllm_ascend.ops.rotary_embedding", _record_cos_and_sin_cache=Mock())
    module(
        "vllm_ascend.utils",
        get_ascend_config=lambda: SimpleNamespace(enable_dsa_cp=False, enable_kv_nz=False),
        enable_sp=lambda: False,
        is_950=lambda: False,
    )
    attention = load("hyv4_runtime_test.attention", "vllm_ascend/models/hy_v4/attention.py")
    config_module = load("hyv4_runtime_test.config", "vllm_ascend/models/hy_v4/config.py")
    module("hyv4_runtime_test.quant_config", get_hyv4_quant_config=lambda quant, config: quant)
    module("vllm.models.hy_v4.nvidia.model", HYV4ForCausalLM=nn.Module)
    module("vllm.models.hy_v4.nvidia.mtp", HYV4MTP=nn.Module)
    model = load("hyv4_runtime_test.model", "vllm_ascend/models/hy_v4/model.py")
    return SimpleNamespace(
        attention=attention,
        backend=backend,
        ops=ops,
        context=current_context,
        device=device,
        npu=torch_npu,
        model=model,
        config=config_module,
        modules=modules,
        module=module,
        load=load,
    )


def _attention(runtime, sparse=True, shared=False, headwise=True, layer_idx=0):
    if shared and layer_idx == 0:
        layer_idx = 1
    config = SimpleNamespace(
        layer_types=["sparse_attention" if sparse else "full_attention"] * 3,
        num_hidden_layers=2,
        shared_layers={layer_idx} if shared else set(),
        rms_norm_eps=1e-6,
        rope_parameters={},
        index_topk=8,
        index_n_heads=2,
        index_head_dim=8,
        gated_mla=True,
        gating_type="headwise" if headwise else "elementwise",
        learnable_sink=True,
    )
    return runtime.attention.AscendHYV4MLAAttention(
        None,
        config,
        16,
        4,
        4,
        4,
        3,
        8,
        6,
        prefix=f"model.layers.{layer_idx}.self_attn",
        topk_indices_buffer=torch.empty(10, 8).int(),
        layer_idx=layer_idx,
    )


@pytest.mark.parametrize("sparse,shared", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("headwise", [False, True])
def test_attention_construction_preserves_parameters_and_selects_backend(runtime, sparse, shared, headwise):
    attention = _attention(runtime, sparse=sparse, shared=shared, headwise=headwise)
    assert attention.fused_qkv_a_proj.weight.shape == (18, 16)
    assert attention.learnable_sink_param.shape == (2,)
    assert attention.learnable_sink_param.dtype == torch.float32
    assert attention.linear_gate.weight.shape == (2 if headwise else 6, 16)
    assert attention.mla_attn.impl.hyv4_sinks is attention.learnable_sink_param
    assert attention.is_sparse is sparse
    assert (attention.indexer is None) is (not sparse or shared)
    assert attention.skip_topk is shared
    assert attention.mla_attn.options["attn_backend"].is_mla()
    if sparse:
        assert attention.mla_attn.impl.use_index_cache
        assert isinstance(attention.mla_attn.impl, runtime.backend.HYV4SFAImpl)
    else:
        assert isinstance(attention.mla_attn.impl, runtime.backend.HYV4MLAImpl)
    names = dict(attention.named_parameters())
    assert "fused_qkv_a_proj.weight" in names
    assert "linear_gate.weight" in names
    assert len({id(p) for p in names.values()}) == len(names)


def test_mtp_layers_always_start_with_their_own_indexer(runtime):
    attention = _attention(runtime, sparse=True, shared=True, layer_idx=2)
    assert attention.indexer is not None
    assert not attention.skip_topk
    attention.skip_topk = True
    assert attention.mla_attn.skip_topk


def test_shared_sparse_layer_requires_an_earlier_producer(runtime):
    original = runtime.attention.compute_skip_topk_layers
    runtime.attention.compute_skip_topk_layers = lambda config: {0, 1}
    try:
        with pytest.raises(ValueError, match="must follow a sparse layer"):
            _attention(runtime, shared=True)
    finally:
        runtime.attention.compute_skip_topk_layers = original


def test_310p_is_rejected_before_attention_construction(runtime, monkeypatch):
    monkeypatch.setattr(
        runtime.attention,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(attention_backend_family="compatibility"),
    )
    with pytest.raises(NotImplementedError, match="310P is unsupported"):
        _attention(runtime)


def test_mtp_rebinds_target_buffer_without_cuda_indexer_op(runtime):
    attention = _attention(runtime)
    model = runtime.model.AscendHYV4MTP.__new__(runtime.model.AscendHYV4MTP)
    nn.Module.__init__(model)
    model.model = SimpleNamespace(layers={"2": SimpleNamespace(mtp_block=SimpleNamespace(self_attn=attention))})
    shared = torch.zeros(4, 8).int()
    model.set_topk_indices_buffer(shared)
    assert attention.topk_indices_buffer is shared
    assert model.model.topk_indices_buffer is shared
    assert not hasattr(attention.indexer, "indexer_op")


def test_sparse_sink_requests_statistics_and_preserves_tnd_layout(runtime):
    backend = runtime.backend.HYV4SFAImpl()
    backend.hyv4_sinks = torch.tensor([0.5, -1.0, 2.0])
    backend.scale = 0.2
    output = torch.randn(5, 3, 7)
    lse = torch.randn(1, 5, 3)
    runtime.device.execute_sparse_flash_attention_process.return_value = (output, lse, torch.ones_like(lse))
    actual = backend._execute_sparse_flash_attention_process(None, None, (), None, None, None, None)
    expected = runtime.ops.sink_scale(output, lse.squeeze(0), backend.hyv4_sinks)
    torch.testing.assert_close(actual, expected)
    assert runtime.device.execute_sparse_flash_attention_process.call_args.kwargs["return_lse"]


@pytest.mark.parametrize("lse_rank", [2, 3])
def test_dense_decode_applies_sink_before_value_projection(runtime, lse_rank):
    backend = runtime.backend.HYV4MLAImpl()
    backend.num_heads, backend.num_heads_padded, backend.head_padding = 3, 4, 1
    backend.num_kv_heads, backend.kv_lora_rank, backend.qk_rope_head_dim = 1, 6, 4
    backend.v_head_dim, backend.scale = 2, 0.3
    backend.hyv4_sinks = torch.tensor([0.3, -1.0, 2.0])
    backend.W_UV = torch.randn(3, 6, 2)
    output = torch.randn(5, 4, 6)
    lse = torch.randn(5, 4)
    runtime.npu.npu_fused_infer_attention_score.return_value = (
        output,
        lse.T if lse_rank == 2 else lse.unsqueeze(-1),
    )
    result = SimpleNamespace(
        ql_nope=torch.randn(5, 3, 6),
        q_pe=torch.randn(5, 3, 4),
        k_nope=torch.randn(2, 8, 1, 6),
        k_pe=torch.randn(2, 8, 1, 4),
    )
    meta = SimpleNamespace(
        decode=SimpleNamespace(
            block_table=torch.tensor([[0, 1]]),
            actual_seq_lengths_q=[5],
            seq_lens_list=[12],
            attn_mask=None,
        ),
    )
    actual = backend._forward_decode(result, 8, meta)
    expected = runtime.ops.sink_scale(output[:, :3], lse[:, :3], backend.hyv4_sinks)
    expected = torch.bmm(expected.transpose(0, 1), backend.W_UV).transpose(0, 1).flatten(-2)
    torch.testing.assert_close(actual, expected)
    kwargs = runtime.npu.npu_fused_infer_attention_score.call_args.kwargs
    assert kwargs["softmax_lse_flag"]
    assert kwargs["actual_seq_lengths"] == [5]


def test_dense_prefill_includes_sink_in_exactly_one_partition(runtime):
    backend = runtime.backend.HYV4MLAImpl()
    backend.num_heads = 3
    backend.hyv4_sinks = torch.randn(3)
    output = torch.randn(5, 3, 7)
    lse = torch.randn(3, 5)
    actual, actual_lse = backend._compute_prefill_context(None, None, (), 4, None, output, lse)
    expected = runtime.ops.sink_scale(output, lse.T, backend.hyv4_sinks)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_lse, torch.logaddexp(lse.T, backend.hyv4_sinks).T)


def test_indexer_uses_configured_topk_and_hyv4_rotary_hook(runtime):
    backend = runtime.backend.HYV4IndexerBackend()
    backend.topk_tokens = 8
    backend.qk_rope_head_dim = 4
    backend.k_cache = SimpleNamespace(kv_cache=(torch.randn(2, 8, 1, 8),))
    metadata = SimpleNamespace(
        actual_seq_lengths_query=torch.tensor([2]),
        actual_seq_lengths_key=torch.tensor([8]),
        block_table=torch.tensor([[0]]),
    )
    indices = torch.arange(8).repeat(2, 1)
    runtime.npu.npu_lightning_indexer.return_value = indices, None
    assert backend._select_topk(None, None, backend, metadata, None) is indices
    assert runtime.npu.npu_lightning_indexer.call_args.kwargs["sparse_count"] == 8
    x = torch.randn(2, 3, 8)
    cos, sin = torch.zeros(2, 1, 1, 4), torch.ones(2, 1, 1, 4)
    rotated = backend._apply_rotary(x, cos, sin)
    torch.testing.assert_close(rotated[..., :4], x[..., :4])
    torch.testing.assert_close(rotated[..., 4::2], -x[..., 5::2])


@pytest.mark.parametrize("sparse", [False, True])
def test_forward_uses_mrope_tables_without_overwriting_shared_metadata(runtime, sparse):
    @dataclass
    class SubMetadata:
        cos: torch.Tensor
        sin: torch.Tensor

    @dataclass
    class DenseMetadata:
        prefill: object
        decode: object
        num_decode_tokens: int

    attention = _attention(runtime, sparse=sparse)
    wrapper = attention.mla_attn
    original_cos, original_sin = torch.ones(5, 1, 1, 4), torch.zeros(5, 1, 1, 4)
    sub = SubMetadata(original_cos, original_sin)
    metadata = sub if sparse else DenseMetadata(sub, sub, 2)
    runtime.context.no_compile_layers = {wrapper.prefix: wrapper}
    runtime.context.attn_metadata = {wrapper.mla_attn.layer_name: metadata}
    wrapper.impl.forward = Mock()
    positions = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]])
    hidden, output = torch.randn(5, 16), torch.empty(5, 16)
    runtime.attention.hy_v4_mla_forward(hidden, positions, output, wrapper.prefix)
    received = wrapper.impl.forward.call_args.args[3]
    expected_cos, expected_sin = runtime.ops.mla_rope_tables(wrapper.hyv4_rotary_emb, positions, hidden.dtype)
    assert received is not metadata
    if sparse:
        torch.testing.assert_close(received.cos, expected_cos)
        torch.testing.assert_close(received.sin, expected_sin)
    else:
        torch.testing.assert_close(received.decode.cos, expected_cos[:2])
        torch.testing.assert_close(received.prefill.cos, expected_cos[2:])
    assert sub.cos is original_cos
    assert sub.sin is original_sin


def test_registration_is_lazy_and_replaces_all_three_architectures(runtime):
    registry = Mock()
    runtime.module("vllm", ModelRegistry=registry)
    runtime.load("hyv4_registration_test", "vllm_ascend/models/__init__.py").register_model()
    registered = {call.args[0]: call.args[1] for call in registry.register_model.call_args_list}
    assert registered["HYV4ForCausalLM"] == "vllm_ascend.models.hy_v4.model:AscendHYV4ForCausalLM"
    assert registered["HYV4MTP"] == "vllm_ascend.models.hy_v4.model:AscendHYV4MTP"
    assert registered["HYV4VLForConditionalGeneration"] == (
        "vllm_ascend.models.hy_v4.vl_model:AscendHYV4VLForConditionalGeneration"
    )
