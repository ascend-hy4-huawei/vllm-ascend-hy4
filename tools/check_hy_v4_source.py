# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the HYV4 Python source contract without importing CUDA/NPU modules."""

import argparse
import ast
from pathlib import Path
from zipfile import ZipFile

REQUIRED_SYMBOLS = {
    "vllm/models/hy_v4/nvidia/attention.py": {"compute_skip_topk_layers", "is_skip_topk_indexer_weight"},
    "vllm/models/hy_v4/nvidia/model.py": {"HYV4ForCausalLM", "HYV4DecoderLayer", "_prepare_hyv4_fp8_scale"},
    "vllm/models/hy_v4/nvidia/mtp.py": {"HYV4MTP", "_create_mtp_quant_config", "_prepare_hyv4_fp8_scale"},
    "vllm/models/hy_v4/nvidia/vl_model.py": {"HYV4VLForConditionalGeneration"},
    "vllm/models/hy_v4/nvidia/mm_preprocess.py": {
        "HYV4VLMultiModalProcessor",
        "HYV4VLProcessingInfo",
        "HYV4VLDummyInputsBuilder",
    },
    "vllm/transformers_utils/configs/hy_v4.py": {"HYV4Config", "HYV4VLConfig"},
    "vllm/model_executor/layers/mla.py": {"MLAModules", "MultiHeadLatentAttentionWrapper"},
}


def check_source(source: Path) -> list[str]:
    errors = []
    archive = ZipFile(source) if source.is_file() else None
    try:
        for path, symbols in REQUIRED_SYMBOLS.items():
            try:
                if archive is None:
                    contents = (source / path).read_text(encoding="utf-8")
                else:
                    matches = [
                        name
                        for name in archive.namelist()
                        if name.endswith("/" + path) and not name.startswith("__MACOSX/")
                    ]
                    if len(matches) != 1:
                        raise FileNotFoundError(path)
                    contents = archive.read(matches[0]).decode("utf-8")
            except (FileNotFoundError, KeyError):
                errors.append(f"Missing required HYV4 source: {path}")
                continue
            tree = ast.parse(contents, filename=path)
            defined = {node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
            # mtp imports the model's scale helper rather than defining it.
            defined.update(
                alias.asname or alias.name
                for node in tree.body
                if isinstance(node, ast.ImportFrom)
                for alias in node.names
            )
            for symbol in sorted(symbols - defined):
                errors.append(f"{path}: missing {symbol}")
            if path.endswith("/layers/mla.py"):
                modules = next(
                    (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MLAModules"), None
                )
                fields = (
                    {node.target.id for node in modules.body if isinstance(node, ast.AnnAssign)} if modules else set()
                )
                for field in {"g_proj", "topk_indices_buffer", "indexer_rotary_emb"} - fields:
                    errors.append(f"{path}: MLAModules is missing {field}")
    finally:
        if archive is not None:
            archive.close()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted vLLM source root or the supplied HYV4 ZIP")
    args = parser.parse_args()
    if not args.source.exists():
        parser.error(f"Source does not exist: {args.source}")
    errors = check_source(args.source)
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(1)
    print("HYV4 source contract passed (including HYV4-VL and the pluggable MLA module fields).")
    print("This checks source interfaces only; runtime imports and NPU inference still require validation.")


if __name__ == "__main__":
    main()
