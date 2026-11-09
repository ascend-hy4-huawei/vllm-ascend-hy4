# SPDX-License-Identifier: Apache-2.0
"""Device-independent regressions for the HY4 CUDA rounding contract.

Load the unchanged helper bodies without importing an NPU runtime. The native
custom-op dispatch, graph replay and real weights are also tested on device.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4"


def load_helpers():
    source = MODEL_DIR / "precision.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith("_")
        or isinstance(node, ast.Assign)
        and all(isinstance(target, ast.Name) and target.id.startswith("_") for target in node.targets)
    ]
    namespace = {"torch": torch, "F": F}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class TestHYV4Precision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_helpers()

    def test_cuda_bf16_silu_rounds_before_multiply(self):
        # Real layer-77 expert-0 regression: fused wider arithmetic gives
        # -18.125; the CUDA scalar_t boundary gives -18.25.
        x = torch.tensor([[4.65625, -3.9375]], dtype=torch.bfloat16)
        before = x.clone()
        actual = self.helpers["_silu_and_mul"](x, 10.0)
        self.assertEqual(actual.item(), -18.25)
        wider = (F.silu(x[:, :1].float()) * x[:, 1:].float()).to(x.dtype)
        self.assertEqual(wider.item(), -18.125)
        self.assertTrue(torch.equal(x, before))

    def test_mxfp8_activation_does_not_round_through_bf16(self):
        # The extra BF16 cast changes an FP8 result even with the same scale.
        x = torch.tensor([[-2.484375, -2.046875]], dtype=torch.bfloat16)
        actual = self.helpers["_mxfp8_silu_and_mul"](x, 10.0)
        self.assertEqual(actual.dtype, torch.float32)
        direct = actual.to(torch.float8_e4m3fn).view(torch.uint8)
        rounded = actual.to(torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8)
        self.assertFalse(torch.equal(direct, rounded))
        self.assertEqual(direct.view(torch.float8_e4m3fn).float().item(), 0.40625)
        self.assertEqual(rounded.view(torch.float8_e4m3fn).float().item(), 0.375)
        fake = self.helpers["_mxfp8_silu_and_mul_fake"](x, 10.0)
        self.assertEqual(fake.dtype, actual.dtype)
        self.assertEqual(fake.shape, actual.shape)

    def test_runner_keeps_w8a8_when_installing_hy4_precision(self):
        source = MODEL_DIR / "moe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HYV4RoutedExperts")

        class OriginalScheme:
            quant_type = "w8a8_mxfp8"

        class HY4Scheme(OriginalScheme):
            def __init__(self, original):
                pass

        class BaseExperts:
            def __init__(self):
                self.quant_method = SimpleNamespace(quant_method=OriginalScheme())

        namespace = {
            "AscendRoutedExperts": BaseExperts,
            "AscendW8A8MXFP8DynamicFusedMoEMethod": OriginalScheme,
            "HYV4MXFP8ExpertMethod": HY4Scheme,
        }
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
        expert = namespace[cls.name]()
        self.assertIsInstance(expert.quant_method.quant_method, HY4Scheme)
        self.assertEqual(expert.quant_method.quant_method.quant_type, "w8a8_mxfp8")

    def test_expert_requantization_keeps_fp32_and_the_model_scale_rule(self):
        source = MODEL_DIR / "moe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HYV4MXFP8ExpertMethod")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply_act_quant")
        quantize = Mock(return_value=("fp8", "scale"))
        namespace = {
            "torch_npu": SimpleNamespace(npu_dynamic_mx_quant=quantize),
            "maybe_normalize_mxfp_scale_layout": lambda scale: scale,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        scheme = SimpleNamespace(act_quant_type=torch.float8_e4m3fn, dynamic_mx_quant_scale_alg=1)
        activation = torch.tensor([[0.391361624]], dtype=torch.float32)
        self.assertEqual(namespace[method.name](scheme, None, activation), ("fp8", "scale"))
        quantize.assert_called_once_with(activation, dst_type=torch.float8_e4m3fn, scale_alg=1)

    def test_routed_clamp_keeps_negative_gate_and_dense_is_unclamped(self):
        x = torch.tensor([[100.0, -100.0, -100.0, 100.0]], dtype=torch.bfloat16)
        result = self.helpers["_silu_and_mul"](x, 10.0)
        self.assertEqual(result[0, 0].item(), -100.0)
        self.assertEqual(result[0, 1].item(), 0.0)
        dense = self.helpers["_silu_and_mul"](x, 0.0)
        self.assertEqual(dense[0, 0].item(), -9984.0)

    def test_experts_keep_quant_hooks_after_the_selected_cuda_activation(self):
        source = MODEL_DIR / "moe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for class_name, activation_name in [
            ("HYV4MXFP8ExpertMethod", "mxfp8_silu_and_mul"),
            ("HYV4UnquantizedExpertMethod", "silu_and_mul"),
        ]:
            with self.subTest(method=class_name):
                cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
                method = next(
                    node
                    for node in cls.body
                    if isinstance(node, ast.FunctionDef) and node.name == "apply_gmm1_act_quant"
                )
                activation = Mock(return_value="rounded_activation")
                namespace = {activation_name: activation}
                exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
                obj = SimpleNamespace(
                    apply_gmm1=Mock(return_value="gate_up"), apply_act_quant=Mock(return_value=("q", "scale"))
                )
                call = SimpleNamespace(swiglu_limit=10.0)
                self.assertEqual(namespace[method.name](obj, call), ("q", "scale"))
                activation.assert_called_once_with("gate_up", 10.0)
                obj.apply_act_quant.assert_called_once_with(call, "rounded_activation")

    def test_monolithic_mc2_uses_staged_activation_and_restores_context(self):
        source = MODEL_DIR / "moe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HYV4MoEFused")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
        context = SimpleNamespace(moe_comm_type="fused", moe_comm_method="original")
        namespace = {
            "torch": torch,
            "_EXTRA_CTX": context,
            "MoECommType": SimpleNamespace(FUSED_MC2="fused", MC2="staged"),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        x = torch.zeros(2, 4)

        def experts(**kwargs):
            self.assertEqual(context.moe_comm_type, "staged")
            context.moe_comm_method = "temporary"
            return kwargs["hidden_states"]

        obj = SimpleNamespace(gate=lambda value: (value, None), experts=experts)
        self.assertTrue(torch.equal(namespace[method.name](obj, x), x))
        self.assertEqual((context.moe_comm_type, context.moe_comm_method), ("fused", "original"))
        obj.experts = Mock(side_effect=RuntimeError("expected failure"))
        with self.assertRaisesRegex(RuntimeError, "expected failure"):
            namespace[method.name](obj, x)
        self.assertEqual((context.moe_comm_type, context.moe_comm_method), ("fused", "original"))


if __name__ == "__main__":
    unittest.main()
