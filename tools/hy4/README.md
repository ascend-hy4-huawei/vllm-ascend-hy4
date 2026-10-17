# HY4 NVIDIA 模块复用与适配运行手册

本目录交付 vLLM 原生模型补丁、checkpoint 检查工具和 OpenAI API 验证工具。
Ascend 侧实现位于 `vllm_ascend/patch/worker/patch_hy_v4.py`，复用 NVIDIA 原生模型构造、权重加载、iHC、MoE 和 MTP。
NPU 补丁接管 attention 与 Indexer；不再为 HY4 在 vLLM-core 增加 NPU 专用的 PluggableLayer 边界。
核心补丁保留原生 VL 支持、当前 API 兼容及 GPU 参考中的多模态位置修复。
完整分析与验证边界见 [REPORT.md](REPORT.md)，部署说明见
[HY4 MXFP8 / VL 教程](../../docs/source/tutorials/models/Hy4-MXFP8-VL.md)。

## 安装

实现目录为 `/vllm-workspace/vllm` 和 `/vllm-workspace/vllm-ascend`。
在当前交付仓库执行，先确认 vLLM 基线与 `vllm-base.txt` 一致：

```bash
bash tools/hy4/apply_vllm_patch.sh /vllm-workspace/vllm
cd /vllm-workspace/vllm
VLLM_TARGET_DEVICE=empty uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e /vllm-workspace/vllm-ascend
.venv/bin/python -c 'import vllm, vllm_ascend; print(vllm.__file__, vllm_ascend.__file__)'
```

本次未升级 `transformers`。现有 vLLM 的二进制扩展需与源码版本匹配；补丁没有新增 C++ 算子。
将交付仓库中的 Ascend 变更同步至实现目录后再安装。避免通过 `PYTHONPATH` 混用两个 checkout。

## 检查权重

浮点与量化权重使用同一个模型实现，由 checkpoint 配置选择已有量化后端。
BF16/FP16 不指定 `--quantization`；ModelOpt MXFP8 由配置自动识别。
ModelSlim W8A8 使用对应的 `quant_model_description.json`；未量化的投影、共享专家和 dense 层保留浮点方法。
量化类型仍须有当前硬件支持的加载器和算子，不代表任意 FP8/FP4 格式都可直接运行。

| 权重类型 | 模型与加载路径 | 本轮验证范围 |
| --- | --- | --- |
| BF16 / FP16 | NVIDIA 原生模型，`quant_config=None` | 构造、模块复用与 MTP 回归；BF16 dummy 启动通过 |
| ModelOpt MXFP8 | 同一模型，已有 Ascend MXFP8 Linear / MoE 后端 | 构造及既有量化回归；完整权重需用本轮代码重新验证 |
| block FP8 | 同一模型，已有 Ascend block FP8 后端 | 构造与已有后端测试；无此格式的 HY4 实权重验证 |
| ModelSlim W8A8 | 同一模型，已有 Ascend ModelSlim 后端 | 浮点缺省、混合分片校验和 MTP 名字映射回归；无此格式的 HY4 实权重验证 |

`/mnt/weight/Hy4-preview` 是 BF16，`/mnt/weight/Hy4-preview-FP8` 是 ModelOpt MXFP8。
浮点权重占用更多内存，需要调整 TP 或 CPU 卸载量；这属于部署容量差异。

检查工具只读取 safetensors 头和索引，不会将全部权重载入内存：

```bash
python tools/hy4/check_checkpoint.py /mnt/weight/Hy4-preview-FP8 \
  --tp 8 --hbm-gib 96 --memory-utilization 0.9 \
  > /workspace/hy4-adaptation/checkpoint.json
```

目录名包含 FP8 并不代表 block FP8；当前 checkpoint 是 ModelOpt MXFP8，组大小 32，
E4M3 权重配 U8 E8M0 scale。不要强制传入 `--quantization fp8` 或 `--quantization ascend`。
当前目录没有视觉权重，不能通过改 `architectures` 字段获得多模态模型。

## 启动与请求

完整启动命令见教程。服务统一从 `/workspace` 直接运行 `vllm serve`，端口 8000。
当前 Hy4 服务使用 `http://127.0.0.1:8000`；初期共享设备验证使用的 `127.0.0.2` 不再作为部署入口。

```bash
python tools/hy4/smoke.py --url http://127.0.0.1:8000 --model hy4 \
  --max-tokens 16 --timeout 900 \
  --output /workspace/hy4-adaptation/smoke.json
```

拿到完整 VL checkpoint 后可增加 `--image /absolute/path/image.png` 和
`--video /absolute/path/video.mp4`。工具覆盖文本、单图、双图和视频，检查 HTTP 200 与非空结果，
不会把 dummy 输出当作语义精度通过。

## 精度 smoke

本次使用独立评估环境，通过当前服务评估 GSM8K 前 5 条，0-shot、生成上限 512 token。
strict-match 与 flexible-extract 均为 0.8；其中一条算出正确数字但格式不符合标准提取器。
原始结果见 `/workspace/hy4-adaptation/full-real-gsm8k.json`。
独立环境使用 lm-eval 0.4.12、huggingface-hub 1.33.0、pyarrow 19.0.1、numpy 1.26.4、tenacity 9.2.1。
保持既有 transformers 5.14.1，复现时只连接 API，不加载第二份模型：

```bash
cd /home/q00939541/vllm-ascend-hy4
HF_HUB_OFFLINE=1 /workspace/hy4-adaptation/eval-venv/bin/python -m pytest -sv \
  tests/e2e/models/test_lm_eval_correctness.py \
  --config tests/e2e/models/configs/Hy4-preview-MXFP8.yaml --tp-size 8 \
  --report-dir /workspace/hy4-adaptation/accuracy-report
```

## 回归检查

```bash
cd /vllm-workspace/vllm-ascend
/vllm-workspace/vllm/.venv/bin/python -m pytest -q \
  tests/ut/models/test_hy_v4.py tests/ut/ops/test_attention_sink.py \
  tests/ut/attention/test_indexer.py \
  tests/ut/quantization/methods/w8a8/test_w8a8_mxfp8.py \
  tests/ut/quantization/configs/test_modelopt_mxfp8_config.py \
  tests/ut/model_executor/test_offloader.py

ASCEND_RT_VISIBLE_DEVICES=2 /vllm-workspace/vllm/.venv/bin/python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_attention.py

cd /vllm-workspace/vllm
.venv/bin/python -m pytest -q tests/transformers_utils/processors/test_hy_v4.py \
  tests/models/test_hy_v4_vl.py tests/models/multimodal/processing/test_hy_v4.py
```

sink 的 ACLGraph 微基准：

```bash
cd /home/q00939541/vllm-ascend-hy4
ASCEND_RT_VISIBLE_DEVICES=2 /vllm-workspace/vllm/.venv/bin/python \
  benchmarks/kernels/benchmark_hy4_attention_sink.py \
  --output /workspace/hy4-adaptation/benchmark-sink.json
```
