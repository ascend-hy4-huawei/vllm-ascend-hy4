# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import struct

import pytest

from tools.hy4.check_checkpoint import GIB, inspect_checkpoint


def write_checkpoint(path):
    (path / "config.json").write_text(json.dumps({"architectures": ["HYV4ForCausalLM"]}))
    header = {
        "model.layers.0.weight": {"dtype": "F8_E4M3", "shape": [2, 32], "data_offsets": [0, 64]},
        "model.mtp_layers.0.weight": {"dtype": "F8_E4M3", "shape": [2, 16], "data_offsets": [64, 96]},
        "vit.block.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [96, 100]},
    }
    data = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + bytes(100))
    index = {key: "model.safetensors" for key in header}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return index


def test_checkpoint_inventory_separates_target_mtp_and_vision(tmp_path):
    write_checkpoint(tmp_path)
    report = inspect_checkpoint(tmp_path)
    assert report["vision_weights_present"]
    assert report["mtp_weights_present"]
    assert report["group_gib"] == {"target": 68 / GIB, "mtp": 32 / GIB}


def test_checkpoint_inventory_rejects_missing_shard(tmp_path):
    write_checkpoint(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="Missing checkpoint shards"):
        inspect_checkpoint(tmp_path)


def test_checkpoint_inventory_rejects_incomplete_tensor_index(tmp_path):
    index = write_checkpoint(tmp_path)
    index["model.layers.0.missing"] = "model.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="Missing indexed tensors"):
        inspect_checkpoint(tmp_path)


def test_checkpoint_inventory_rejects_truncated_tensor_data(tmp_path):
    write_checkpoint(tmp_path)
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated or invalid tensor data"):
        inspect_checkpoint(tmp_path)
