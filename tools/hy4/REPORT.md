# HY4 适配分析与验证记录

## 输入与环境

- GPU 参考：`/home/q00939541/vLLM-Hy3-preview-feature-opensource-support-hy-v4-vl.zip`。
- A3 文本参考：[vllm-ascend PR #15377](https://github.com/vllm-project/vllm-ascend/pull/15377)。
- vLLM 基线：`vllm-base.txt`；Ascend 基线：`99eeba95d`。
- 验证环境保留任务开始前已有的 9 个未提交文件变更（FastAPI 约束与 A5 普通注意力 KV 连续性修复）。
  本次提交不包含这些原有变更；原始内容保存在 `/workspace/hy4-adaptation/preexisting.diff`。
- 实测硬件：8 × Ascend950DT（A5），每卡标称 96 GiB；CANN 9.1.0、
  torch 2.10.0、torch-npu 2.10.0.post4、transformers 5.14.1。
- 初期 GLM-5.3-Flash 占用每卡约 81.5 GiB，在共享设备上完成 CPU 卸载文本验证。
  后按用户要求停止已核实身份的 `glm53-fp8cp` 容器，再进行 8 卡独占验证。
  验证使用独立虚拟环境，未升级 transformers。

## checkpoint 审计

`/mnt/weight/Hy4-preview-FP8` 的 130 个分片、2838 个索引项完整。
目标模型权重 748.062 GiB，MTP 权重 9.816 GiB，总计 757.878 GiB。
量化格式为 ModelOpt MXFP8（E4M3 + 每 32 元素一组的 E8M0 scale），不是普通 block FP8。
目录不含视觉配置、processor 或视觉权重。另一个 BF16 下载目录尚有 `.part` 文件，未用作验证输入。

模型包含 78 层、hidden size 6144、64 个注意力头、kv_lora_rank 512、
qk_nope/rope 192/64、v_head_dim 256、256 个 routed experts、Top-8、1 个 shared expert，
以及 iHC、elementwise attention gate、learnable sink、共享 DSA TopK 和 1 层 MTP。
配置中的 1M 上下文长度仅是模型配置，不等于本次已验证容量。

## 实现选择

保留 vLLM-core NVIDIA HY4 文本实现，通过 NPU worker patch 复用原生构造与加载流程。
2026-10-17 改为在 NVIDIA 模块内绑定 NPU attention，移除上一阶段新增的 HY4 PluggableLayer 边界。
Ascend patch 复用 SFA wrapper、Indexer、MoE 和量化后端；未在 Ascend 插件中新增模型文件，未增加 runner 分支。
GPU 早期版本仅提取 VL 模型、视觉编码器、processor、配置和对应测试，修复当前 processor/cache API 差异。
核心补丁保留原生 VL、API 兼容、GPU 参考位置修复和通用 offloader 拷贝方法；NPU 差异留在 Ascend patch。

- DSA indexer 保留 HY4 的 `[nope, pe]` 排列和 interleaved RoPE；已有模型默认路径不变。
- SFA 返回 softmax 统计量，按 `sigmoid(LSE - sink)` 缩放输出，实现零 value 的 learnable sink。
- VL MRoPE 按时间/高度/宽度选择频率；CANN interleave RoPE 的输出排列通过 NPU 与原生参考验证。
- MXFP8 的 `kv_b_proj` 在加载时解量化为 BF16，供 MLA 吸收。未将整个 checkpoint 转为 BF16。
- 视觉模块保留 BF16。FP8 WK 权重与 scale 必须成对，缺失时显式报错。
- CPU 预取模式下释放量化处理过程的额外 tensor 别名，避免所有已卸载层仍持有 NPU 存储。
- 转置 MXFP8 权重的预取按匹配的 dense ND 底层存储拷贝，避免 torch_npu 生成 pageable CPU 临时张量。
  为核心 offloader 增加一个可覆盖的拷贝方法；Ascend 侧仅对相同形状/stride、无重叠无空洞、非 NZ 存储启用。
  其他布局沿用原拷贝路径，CPU 测试覆盖布局不匹配、空洞、NZ 和非零 storage offset。
- DCP 的全局 sink/LSE 合并、VL PCP 的视觉位置切分尚未实现，入口显式拒绝对应配置。

## 分阶段证据

日志与请求原文保存在 `/workspace/hy4-adaptation`。裁剪模型保留真实算子和相应权重形状，
但减少层数/专家数，因此不能作为完整模型语义精度证据。

| 验证对象 | 已验证内容 | 证据文件 |
| --- | --- | --- |
| 文本 dummy，3 层 | DSA、共享 TopK、iHC、gate、sink、FULL decode ACLGraph；文本与 batch 请求 200 | `dummy-graph-3.log`、`dummy-graph-requests.json` |
| VL dummy，3 层 | 文本、单图、双图、4 帧视频请求 200；decode ACLGraph | `dummy-vl-graph-2.log`、`dummy-vl-requests.json` |
| TP2 dummy | EP + flashcomm1 + decode ACLGraph，请求 200 | `dummy-tp2-flashcomm1-2.log`、`dummy-tp2-flashcomm1-requests.json` |
| MTP dummy | 1 个 speculative token；FULL decode 捕获尺寸 1/2/4，请求 200 | `dummy-mtp.log`、`dummy-mtp-requests.json` |
| 真实权重 2 层 | 完整 hidden/head 形状、8 experts；卸载与常驻输出/logprobs 一致 | `real-two-layer-pageable-requests.json` |
| 真实权重 3 层 | 两个 MoE 层共享预取缓冲区，含共享 TopK；3 次对比最大 logprob 差为 0 | `real-three-layer-pageable-requests.json` |
| 完整 78 层，CPU 卸载 | TP8 + EP；batch2 completion 返回有限 logprobs，算术 chat 返回 `2` | `full-real-offload-gate.log`、`full-real-requests.json` |
| 完整 78 层，13 层 MoE 卸载 | TP8 + EP + FlashComm1 + FULL decode ACLGraph + MTP1；5 次请求均 200 | `full-free-feature-gate-2.log`、`full-free-feature-requests.json` |
| 完整模型容量补充 | batch8 completion 均有效；16,030 token 输入正确回答 `2` | `full-free-capacity.log`、`full-free-capacity-requests.json` |

上述完整模型文本验证中，4 token 的 batch2 completion 耗时 419.38 秒，算术 chat 耗时 167.07 秒。
这组共享设备、全层 pageable 卸载的数据仅作功能基线，后续独占验证另行记录。
独占配置下，首次 batch2 completion 为 7.42 秒，重复请求为 2.87 秒；算术 chat 为 2.12 秒，
国家名称回答为 `中国`，2078 token 长输入请求返回 `2`、耗时 5.34 秒。
完整模型捕获尺寸 8/16，耗时约 3 秒、占用 0.48 GiB；日志确认 ACL graph replay 实际执行。
这组 smoke 的 MTP 计数为 drafted 11、accepted 7，接受率约 63.6%，仅代表该组短请求。
同配置重复 completion 的输出与 logprobs 完全一致；与初期 eager 基线输出相同，
跨配置最大 logprob 差为 0.2904，不能宣称跨执行配置逐值一致或完整精度已对齐。
补充 batch8、4 token completion 耗时 3.99 秒；16,030 token 输入耗时 22.81 秒、输出 `2`。
该长输入包含重复文本，不代表真实长文理解基准。
多模态真实精度仍需完整 HYV4VLForConditionalGeneration checkpoint；不得用当前纯文本权重替代。

## 测试与性能边界

核心 VL/processor 测试 53 passed、25 skipped（CUDA 专属项）；SFA/MLA 既有回归 248 passed。
Ascend 集中回归 105 passed；随后新增的 API 评估报告参数测试单独通过（评估配置测试共 5 项）。
预取布局专项回归 9 passed；新增的 BF16、FP8、U8 pinned 权重图捕获/两次回放测试 3 passed。
新增 NPU 测试覆盖 FP16/BF16 sink 对照、MRoPE 对照，以及 4096 上下文、TopK 2048 的非稠密 indexer。
真实 3 层权重的卸载对照测试验证了重复生成时预取缓冲区的复用正确性。

完整 UT 在 `--maxfail=5` 下得到 985 passed、9 skipped、5 failed。
用基线 checkout 加原有用户变更复测，得到相同的 5 个失败：一个 310P MagicMock 被传入 NPU 算子，
四个 PCP 测试存在全套运行时的 mock 类型污染。证据为 `ut-full-2.log` 和 `ut-baseline-full.log`。

200 次 ACLGraph 回放的 sink 微基准：T/H=1/8 为 22.41 µs，16/64 为 26.80 µs，
128/64 为 39.86 µs。测试在共享设备上进行，仅衡量新增 sink 处理；不代表完整模型吞吐。

8 卡目标权重的理想均分下界为 93.51 GiB/卡，超过设备实际可用显存，必须卸载部分层或增加设备。
独占验证选择每 6 层卸载 1 个 MoE 层（共 13 层），其余权重驻 NPU。
带 MTP 的权重约 83.62 GiB/卡，预取静态缓冲区 1.2457 GB/卡，另保留 2 GiB KV cache。
当前配置为 `max-model-len=16384`、`max-num-seqs=8`，KV 容量为 22,144 token。
128k + bs16 尚未验证：仅 BF16 MLA 主 KV 在 128k 下已约 10.97 GiB/卡，
再计 indexer、MTP 与 workspace 后超过该卸载配置的剩余显存。
继续扩展需要增加卸载层数、增加设备或另行验证缓存量化方案。

## 已遇问题

- 小型 dummy hidden size 256 不满足当前 NPU prolog 约束，调整为受支持的 1024 后通过。
- 默认 HCCL 端口与已有任务冲突；验证进程使用 CANN 的两个 socket port range `auto` 配置。
- 全模型 pinned host allocation 触发 `aclrtMallocHostWithCfg` 207001；
  使用 vLLM 已有 `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` 切换 pageable host memory。
- 只卸载 MLP 时，完整权重加载/处理结束后，预取缓冲区创建仍显存不足；继续扩大卸载范围验证。
- 扩大卸载范围后，权重显存约 4.81 GiB/卡，静态预取缓冲区约 1.33 GB/卡。
  单 worker RSS 最高约 187 GiB；共享设备验证需预留足够主机内存。
- 独占设备首次启用完整模型图捕获时，转置 pinned 权重触发 CANN `EE1016`：
  `The pageable memory copy task does not support graph capture`。
  独立小测试确认是 strided `copy_` 的临时存储导致；同一数据按 dense 底层存储拷贝后捕获/回放通过。
  对照日志：`probe-copy-normal.log`、`probe-copy-flat.log`，专项回归：`ut-offloader-flat-copy.log`、`e2e-prefetch-graph-copy.log`。
- NUMA 分布造成加载速度差异；只调整本次慢 worker 的 CPU 亲和性后继续加载。
  启动末尾的自动 NUMA 页迁移又耗时约 5 分钟，随后自行结束。部署命令关闭自动 CPU 绑定以避免该步骤。
- 首次格式检查的 secret scanner 下载了 x86 二进制，shellcheck 也未安装；
  在独立工具目录安装官方 ARM64 二进制后重新检查，无需修改仓库检查策略。

## 后续边界

真实 VL checkpoint、完整数据集与 GPU 对照精度、规模吞吐与 MTP 接受率、A3 MXFP8 算子能力、
多节点/CP、长上下文和长期稳定性均需对应资源继续验证。
A3 0day 的 Ascend W8A8 权重和当前 ModelOpt MXFP8 权重采用不同算子路径，不能互相替代验证结论。
采用的工作流见 [vllm-ascend-model-adapter SKILL.md](../../.agents/skills/vllm-ascend-model-adapter/SKILL.md)。
本任务没有来源 issue，未向外部仓库发送消息。

## 文本精度 smoke

`lm-eval 0.4.12` 通过已启动的 OpenAI chat API 评估 GSM8K 前 5 条，0-shot、temperature 0、
`reasoning_effort=no_think`、最多 512 个输出 token，并加入仅输出最终数字的 system instruction。
strict-match 与 flexible-extract 均为 0.8（4/5）。第 5 条实际算出正确数字 `20`，
但返回 `\boxed{20}`，未满足任务标准提取格式，按原评估结果保留为失败。
该小样本结果不能作为完整 GSM8K 或量化精度对齐结论。

初次 16 token 上限造成 4 条回答截断，已保留 `full-real-gsm8k-truncated-16.json`，
随后按 512 token 上限重新评估；未修改任务提取器以提升分数。
最终原文与结果见 `full-real-gsm8k.json`、`full-real-gsm8k-4.log`，配置见
`tests/e2e/models/configs/Hy4-preview-MXFP8.yaml`。
评估独立环境使用 huggingface-hub 1.33.0、pyarrow 19.0.1、numpy 1.26.4、tenacity 9.2.1。
修复了评估环境的 hub 版本约束与 YAML numpy scalar 序列化问题，服务依赖未改动。

## 主要变更入口

| 文件 | 内容 |
| --- | --- |
| `tools/hy4/vllm.patch` | 原生 VL、GPU 参考位置修复、processor/config/注册与测试，无 NPU 专用 MLA 边界 |
| `vllm_ascend/patch/worker/patch_hy_v4.py` | Ascend MLA / Indexer 接入、gate、MRoPE、CP 约束 |
| `vllm_ascend/attention/indexer.py` | HY4 部分 RoPE 布局，保留其他模型 Triton 快速路径 |
| `vllm_ascend/attention/sfa_v1.py`、`vllm_ascend/ops/attention_sink.py` | sink 的 SFA 统计量处理 |
| `vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py` | kv_b 解量化和卸载存储别名清理 |
| `vllm_ascend/model_executor/offloader/prefetch.py` | 转置 pinned ND 权重的图兼容预取拷贝 |
| `tests/e2e/models/test_lm_eval_correctness.py` | 已启动服务的 API 评估，保留服务实际 TP/EP/执行模式 |
| `tools/hy4/validation.json` | 实测请求文件校验和、测试统计、微基准与验证边界 |

## 2026-10-17 原生模块复用改造

- NVIDIA 原生构造创建投影、sink、gate、共享 TopK 和 Indexer；NPU 补丁只替换 attention 接入。
  构造末尾的 MLA 参数先暂存，再构造唯一的 Ascend wrapper，避免遗留 attention 重复注册 KV cache。
- 同一模型接受 `quant_config=None`、ModelOpt MXFP8、block FP8 或 ModelSlim 配置。
  沿用各量化后端的能力边界，没有把浮点权重强制量化，也没有增加按量化类型分叉的模型实现。
- ModelSlim 的 HY4 experts-only 描述允许省略浮点 packed 分片；部分分片量化、部分缺失仍报错。
  其他模型保留严格缺失检查；MTP 描述映射到 `model.mtp_layers.*`，避免误当成浮点层。
- 同步 GPU 参考中的二维位置处理，覆盖 attention、Indexer 和 MTP。
  CPU 回归验证 VL 的三轴位置不会使 MTP embedding 从二维扩为三维。
- BF16 权重目前已下载完整。新代码的真实 BF16/MXFP8 推理、curl 与 GPQA 验证需独立记录；
  上文 2026-10-16 的完整模型与精度结果属于上一阶段，不可直接作为本轮验收结果。
- NPU 默认 Indexer 与 GPU FP8 Indexer 的数值路径仍需精度对照；本轮没有声称逐值等价。
- 本轮定向回归 209 passed；原生 VL/processor 回归 53 passed、25 skipped。
  全套 UT 在 `--maxfail=5` 下为 990 passed、9 skipped、5 failed，失败用例与此前基线记录一致。
  `bash format.sh ci` 全项通过；核心补丁可在干净基线应用，生成的 19 个文件与运行目录一致。
