from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.offloader.base import NoopOffloader

from vllm_ascend.model_executor.offloader.base import create_offloader
from vllm_ascend.model_executor.offloader.prefetch import _is_using_nz_weight, _ModuleOffloader


def test_create_offloader_without_config_returns_noop():
    offloader = create_offloader(None)

    assert isinstance(offloader, NoopOffloader)


def test_create_offloader_for_non_prefetch_backend_returns_noop():
    offload_config = SimpleNamespace(
        offload_backend=None,
        prefetch=None,
    )

    offloader = create_offloader(offload_config)

    assert isinstance(offloader, NoopOffloader)


def test_is_using_nz_weight_handles_invalid_npu_format(monkeypatch):
    param = SimpleNamespace(
        data=SimpleNamespace(device=SimpleNamespace(type="npu")),
    )

    monkeypatch.setattr(
        "vllm_ascend.model_executor.offloader.prefetch.torch_npu.get_npu_format",
        lambda _: object(),
        raising=False,
    )

    assert not _is_using_nz_weight(param)


@pytest.mark.parametrize(
    "source_stride,target_stride,is_nz,flatten",
    [
        ((12, 4, 1), (12, 4, 1), False, False),
        ((12, 1, 3), (12, 1, 3), False, True),
        ((12, 1, 3), (12, 4, 1), False, False),
        ((24, 1, 6), (24, 1, 6), False, False),
        ((12, 1, 3), (12, 1, 3), True, False),
    ],
)
def test_prefetch_copy_preserves_dense_layout_and_falls_back_for_other_storage(
    monkeypatch, source_stride, target_stride, is_nz, flatten
):
    source = torch.empty_strided((2, 3, 4), source_stride)
    source.copy_(torch.arange(source.numel()).reshape(source.shape))
    target = torch.empty_strided(source.shape, target_stride)
    target.fill_(-1)
    seen_shapes = []
    original_copy = torch.Tensor.copy_

    def record_copy(destination, value, non_blocking=False):
        seen_shapes.append(tuple(value.shape))
        assert non_blocking
        return original_copy(destination, value, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    monkeypatch.setattr("vllm_ascend.model_executor.offloader.prefetch._is_using_nz_weight", lambda _: is_nz)
    offloader = _ModuleOffloader.__new__(_ModuleOffloader)
    offloader._copy_param_to_static(source, target)
    torch.testing.assert_close(target, source)
    assert seen_shapes == [(source.numel(),) if flatten else tuple(source.shape)]


def test_prefetch_copy_preserves_nonzero_storage_offsets():
    source_storage = torch.arange(64, dtype=torch.float32)
    target_storage = torch.full_like(source_storage, -1)
    source = source_storage.as_strided((2, 3, 4), (12, 1, 3), storage_offset=5)
    target = target_storage.as_strided(source.shape, source.stride(), storage_offset=7)
    offloader = _ModuleOffloader.__new__(_ModuleOffloader)
    offloader._copy_param_to_static(source, target)
    torch.testing.assert_close(target, source)
    assert torch.all(target_storage[:7] == -1)
    assert torch.all(target_storage[31:] == -1)
