# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

GIB = 1024**3


def inspect_checkpoint(model: Path) -> dict:
    config = json.loads((model / "config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = set(index.values())
    missing = sorted(name for name in shards if not (model / name).is_file())
    if missing:
        raise ValueError(f"Missing checkpoint shards: {missing}")
    sizes = Counter()
    groups = Counter()
    for name in sorted(shards):
        shard_path = model / name
        with shard_path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > shard_path.stat().st_size - 8:
                raise ValueError(f"Truncated safetensors header in {name}.")
            header = json.loads(stream.read(length))
        data_size = shard_path.stat().st_size - 8 - length
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if index.get(key) != name:
                raise ValueError(f"Tensor {key} is absent from the index or assigned to another shard.")
            start, end = entry["data_offsets"]
            if not 0 <= start <= end <= data_size:
                raise ValueError(f"Truncated or invalid tensor data for {key} in {name}.")
            size = end - start
            sizes[entry["dtype"]] += size
            groups["mtp" if ".mtp_layers." in key else "target"] += size
        absent = set(key for key, shard in index.items() if shard == name) - header.keys()
        if absent:
            raise ValueError(f"Missing indexed tensors in {name}: {sorted(absent)}")
    vision = any(key.startswith(("vit.", "visual.", "vision_tower.", "vision_model.")) for key in index)
    return {
        "model": str(model.resolve()),
        "architectures": config.get("architectures"),
        "quantization": config.get("quantization_config"),
        "shards": len(shards),
        "tensors": len(index),
        "dtype_gib": {key: size / GIB for key, size in sizes.items()},
        "group_gib": {key: size / GIB for key, size in groups.items()},
        "vision_weights_present": vision,
        "mtp_weights_present": groups["mtp"] > 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect HY4 checkpoint headers without loading tensors.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--hbm-gib", type=float, default=96)
    parser.add_argument("--memory-utilization", type=float, default=0.9)
    args = parser.parse_args()
    if args.tp <= 0 or args.hbm_gib <= 0 or not 0 < args.memory_utilization <= 1:
        parser.error("tp/HBM must be positive and memory utilization must be in (0, 1].")
    report = inspect_checkpoint(args.model)
    minimum = report["group_gib"].get("target", 0) / args.tp
    report["target_weight_lower_bound_gib_per_rank"] = minimum
    report["budget_gib_per_rank"] = args.hbm_gib * args.memory_utilization
    report["target_weights_exceed_budget"] = minimum >= report["budget_gib_per_rank"]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
