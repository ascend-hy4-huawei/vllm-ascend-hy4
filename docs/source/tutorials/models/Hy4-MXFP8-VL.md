# HY4 NVIDIA 模块复用、浮点与量化适配

## 简介

本教程对应当前源码中的 HY4 插件适配，以及 `tools/hy4/vllm.patch` 中的原生 VL 支持。
本地权重 `/mnt/weight/Hy4-preview-FP8` 是纯文本 `HYV4ForCausalLM`，采用 ModelOpt MXFP8。
`/mnt/weight/Hy4-preview` 为 BF16，使用同一个 NVIDIA 模型类及 NPU worker 补丁。
模型实现不按量化格式分叉；checkpoint 配置与已有硬件后端决定各层的权重加载和执行方法。
FP16、block FP8、ModelSlim W8A8 的兼容性测试范围见 `tools/hy4/README.md`，不能替代对应实权重验证。
多模态入口为 `HYV4VLForConditionalGeneration`，需要包含视觉编码器与 processor 的完整 checkpoint。
完整验证记录见仓库 `tools/hy4/REPORT.md`。

已有的 [A3 W8A8 教程](Hy4-preview.md) 使用另一种量化格式和发布镜像；本页命令针对本次源码与 MXFP8 权重。

## 支持功能

| 功能 | 验证状态 | 限制 |
| --- | --- | --- |
| HY4 DSA、sink、gate、iHC | 完整 78 层真实权重请求通过 | 算子对照与重复生成测试通过 |
| ModelOpt MXFP8 | 完整权重加载与生成通过 | 实测 A5；A3 原生 MXFP8 算子未验证 |
| TP / EP | 完整权重 TP8 + EP 请求通过 | 本机 8 卡需卸载部分层 |
| ACLGraph | 完整权重捕获尺寸 8/16，请求实际回放 | 依赖 pinned ND 预取拷贝修复 |
| flashcomm1 | 完整权重与 EP/ACLGraph/MTP 联合请求通过 | 未做规模吞吐测试 |
| MTP | 完整权重 1 token 推测解码通过 | 短请求 drafted 11、accepted 7；非完整接受率评估 |
| 单图 / 多图 / 视频 | dummy 请求通过 | 当前权重缺视觉部分，真实 VL 精度待验证 |
| 视觉 encoder graph | 关闭 | decode graph 可独立使用 |
| DCP / VL PCP | 显式不支持 | sink 全局合并、视觉位置切分尚需实现 |

## 环境准备

NPU 适配集中在 worker 补丁：原生 NVIDIA 构造函数创建投影、gate 和 Indexer，随后接入 Ascend MLA/SFA。
核心补丁中的 attention 变更仅保留 GPU 参考的稀疏层别名与多模态 RoPE 修复。
VL 与 MTP 共用原生模块；MTP 使用时间轴 token 位置生成掩码，避免多模态位置使 embedding 多出一维。

本次在现有 Ascend950DT A5 容器中验证：CANN 9.1.0、torch 2.10.0、torch-npu 2.10.0.post4、
transformers 5.14.1。没有升级 transformers，也没有构建新的 NPU kernel。

=== "现有开发容器"

    使用已有设备和权重挂载，检查 `npu-smi info`，确认模型和主机内存容量。
    源码目录固定为 `/vllm-workspace/vllm` 与 `/vllm-workspace/vllm-ascend`。
    按仓库 `tools/hy4/README.md` 应用核心补丁并安装两个 editable package。

=== "新容器"

    按 [安装指南](../../getting_started/installation.md) 配置与设备匹配的 CANN/PyTorch 开发环境，
    将权重挂载到 `/mnt/weight`，源码挂载到上述目录，验证目录挂载到 `/workspace`。
    本次未验证独立发布镜像；不能直接用 A3 W8A8 镜像替代 A5 MXFP8 环境。

完整目标权重约 748.06 GiB，另有 9.82 GiB MTP 权重。
TP8 在不卸载时的理想权重下界约 93.51 GiB/卡，还需 KV cache 和 workspace。
下列命令每 6 层卸载 1 个 MoE 层，共 13 层；其余权重驻 NPU。
带 MTP 的权重约 83.62 GiB/卡，静态预取缓冲区约 1.25 GB/卡，另预留 2 GiB KV cache。
主机卸载存储共约 120.7 GiB，构造与重排阶段还需额外内存。

## 部署

命令针对 8 张空闲 A5 NPU，使用 pinned 主机内存，关闭 NZ 权重转换。
原生补丁和 Ascend 实现需同时更新：转置权重通过 dense 底层存储拷贝保留 pinned 内存，供图捕获使用。
两个 HCCL port range 配置允许 CANN 自动选择端口。

```bash
cd /workspace
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_NPU_SOCKET_PORT_RANGE=auto \
HCCL_HOST_SOCKET_PORT_RANGE=auto \
/vllm-workspace/vllm/.venv/bin/vllm serve /mnt/weight/Hy4-preview-FP8 \
  --served-model-name hy4 --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 2147483648 --gpu-memory-utilization 0.95 \
  --offload-backend prefetch \
  --offload-group-size 6 --offload-num-in-group 1 --offload-prefetch-step 1 \
  --offload-params w13_weight w2_weight w13_weight_scale w2_weight_scale \
  --additional-config '{"weight_nz_mode":0,"enable_cpu_binding":false,"enable_flashcomm1":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

CPU 卸载会增加数据传输开销；本次将卸载范围缩小到 13 个 MoE 层。
BF16 权重不需要量化参数。将模型路径改为 `/mnt/weight/Hy4-preview`，并按浮点权重容量增加卸载层数；
浮点 MoE 的 `--offload-params` 只列 `w13_weight w2_weight`，不列量化 scale 参数。
关闭自动 CPU 绑定可避免启动末尾的大规模 NUMA 页迁移。
请求与性能结果见分析报告；不能把 `Application startup complete` 单独当作验证通过。

隔离图捕获问题时，可移除 `--compilation-config` 并加入 `--enforce-eager`。
若 pinned 主机分配失败，可同时使用 `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` 与 eager；
pageable 主机拷贝不支持本环境的图捕获。
定位 MTP 问题时可移除 `--speculative-config`，其余参数保持一致。

## 功能验证

先访问模型列表，再发送请求。Hy4 的模板使用 `reasoning_effort=no_think` 关闭思考，
通过 `chat_template_kwargs` 传递，避免误用其他模型的 `enable_thinking` 参数。

```bash
curl --noproxy '*' http://127.0.0.1:8000/v1/models
curl --noproxy '*' http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4","messages":[{"role":"user","content":"1+1等于几？只回答数字。"}],
       "temperature":0,"max_tokens":16,
       "chat_template_kwargs":{"reasoning_effort":"no_think"}}'
```

多模态验证使用仓库 `tools/hy4/smoke.py --image ... --video ...`。
加载 VL checkpoint 时必须同时存在视觉权重与匹配的 processor 配置；不要将纯文本权重改名为 VL 模型。
视觉模块使用 BF16，视频 processor 保留其独立的 temporal patch 配置。

## 精度评估

裁剪模型和 dummy 的输出仅用于算子、数据流、接口及卸载一致性验证。
完整文本模型和真实 VL 的精度需独立记录样本数、生成上限、模板参数、量化格式与硬件环境。
当前没有可宣称通过的完整 VL 精度数据。

完整文本 checkpoint 的 GSM8K smoke：前 5 条、0-shot、temperature 0、生成上限 512 token、
`reasoning_effort=no_think`，system instruction 要求 `#### <number>` 格式。

| 任务 | 样本数 | strict-match | flexible-extract |
| --- | --- | --- | --- |
| GSM8K smoke | 5 | 0.8 | 0.8 |

第 5 条返回正确数值 `\boxed{20}`，未满足标准提取格式，按评估器原结果计失败。
该结果仅验证评估链路，不能代替完整精度基准。配置为
`tests/e2e/models/configs/Hy4-preview-MXFP8.yaml`，复现命令见 `tools/hy4/README.md`。

## 性能

新增 sink 的 ACLGraph 微基准在 A5 共享设备上测得约 22.41–39.86 µs，
覆盖 token 数 1/16/128、head 数 8/64；这不是模型端到端性能。
完整模型首次 batch2、4 token completion 为 7.42 秒，重复请求 2.87 秒；算术 chat 为 2.12 秒。
该组 smoke 的 MTP 接受率为 7/11；完整模型吞吐与长时间接受率仍需专门评估。

本次未验证 128k + bs16：128k 的 BF16 MLA 主 KV cache 已约 10.97 GiB/卡，
再计 indexer、MTP 与 workspace 后超过当前 13 层卸载配置的剩余显存。
当前部署设置 16k 上下文、最多 8 个并发序列，KV 总容量为 22,144 token，不能同时承载 8 条满长请求。
实际通过 batch8 短请求，以及单条 16,030 token 的重复文本输入；后者耗时约 22.81 秒。
模型配置的 1M 上下文长度不能直接作为 Ascend 实测容量。
