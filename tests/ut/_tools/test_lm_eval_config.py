# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml


@pytest.fixture
def harness(monkeypatch):
    # Exercise configuration handling without loading an evaluation model or
    # making lm-eval a dependency of CPU unit tests.
    evaluator = SimpleNamespace(simple_evaluate=Mock())
    monkeypatch.setitem(sys.modules, "lm_eval", evaluator)
    source = Path(__file__).parents[2] / "e2e/models/test_lm_eval_correctness.py"
    spec = importlib.util.spec_from_file_location("hy4_eval_config_test", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, evaluator


def test_local_chat_uses_existing_server(harness):
    module, _ = harness
    config = {
        "model_type": "local-chat-completions",
        "model_name": "/mnt/weight/Hy4-preview-FP8",
        "serve": {"served_model_name": "hy4", "base_url": "http://127.0.0.2:8000/v1/chat/completions"},
    }
    args = module.build_model_args(config, 8)
    assert args["model"] == "hy4"
    assert args["base_url"].endswith("/v1/chat/completions")
    assert not args["tokenized_requests"]
    assert "tensor_parallel_size" not in args


def test_local_chat_requires_endpoint(harness):
    module, _ = harness
    with pytest.raises(KeyError, match="base_url"):
        module.build_model_args({"model_type": "local-chat-completions", "serve": {"served_model_name": "hy4"}}, 8)


def test_offline_model_configuration_still_uses_tp(harness):
    module, _ = harness
    args = module.build_model_args({"model_name": "existing-model", "serve": {"enable_expert_parallel": True}}, 2)
    assert args["pretrained"] == "existing-model"
    assert args["tensor_parallel_size"] == 2
    assert args["enable_expert_parallel"]


def test_api_report_preserves_server_parallel_and_execution_settings(harness, tmp_path, monkeypatch):
    module, _ = harness
    config = {
        "model_name": "/mnt/weight/Hy4-preview-FP8",
        "model_type": "local-chat-completions",
        "serve": {
            "served_model_name": "hy4",
            "base_url": "http://127.0.0.2:8000/v1/chat/completions",
            "tensor_parallel_size": 8,
            "enable_expert_parallel": True,
            "enforce_eager": True,
        },
        "tasks": [{"name": "gsm8k"}],
    }
    template = Mock()
    template.render.return_value = "report"
    environment = Mock()
    environment.get_template.return_value = template
    monkeypatch.setattr(module, "Environment", Mock(return_value=environment))
    module.generate_report(8, config, {"rows": []}, tmp_path, module.EnvConfig(*(["test"] * 7)))
    assert template.render.call_args.kwargs["parallel_mode"] == "TP8 + EP"
    assert template.render.call_args.kwargs["execution_model"] == "Eager"


def test_generation_settings_reach_evaluator(harness, tmp_path, monkeypatch):
    module, evaluator = harness
    config = {
        "model_name": "existing-model",
        "tasks": [{"name": "gsm8k", "metrics": [{"name": "exact_match,strict-match", "value": 1.0}]}],
        "num_fewshot": 0,
        "system_instruction": "Answer with only the final number.",
        "gen_kwargs": {"max_gen_toks": 64, "chat_template_kwargs": {"reasoning_effort": "no_think"}},
    }
    evaluator.simple_evaluate.return_value = {
        "results": {"gsm8k": {"exact_match,strict-match": 1.0, "exact_match_stderr,strict-match": 0.0}}
    }
    monkeypatch.setattr(module, "generate_report", Mock())
    config_file = tmp_path / "eval.yaml"
    config_file.write_text(yaml.safe_dump(config))
    module.test_lm_eval_correctness_param(config_file, 2, tmp_path, None)
    assert evaluator.simple_evaluate.call_args.kwargs["gen_kwargs"] == config["gen_kwargs"]
    assert evaluator.simple_evaluate.call_args.kwargs["num_fewshot"] == 0
    assert evaluator.simple_evaluate.call_args.kwargs["system_instruction"] == config["system_instruction"]
