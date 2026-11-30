# Ascify

**将 CUDA C/C++ 源码转换到昇腾（Ascend）。**

[English](README.md) · 简体中文 · [使用手册](docs/user-guide.zh-CN.md) · [文档索引](docs/README.md)

Ascify 使用 Clang 分析 CUDA 源码，将支持的 API 和核函数结构改写为 Ascify
兼容层与 Ascend ACL 接口。`ascify-clang` 输出源码，再由目标 CANN 工具链完成
编译、链接和设备验证。

```text
CUDA 源码  →  ascify-clang  →  Ascend 兼容源码  →  CANN 编译与设备测试
```

## 能力与边界

- 转换支持范围内的 CUDA Runtime 和设备端构造，提供统计与可选的 JSON 转换回执。
- 按需递归转换本地头文件，检查依赖来源，并将输出作为一个事务发布。
- 提供 SIMT 兼容路径，以及需要显式启用的 Softmax、RMSNorm、LayerNorm SIMD+SIMT 混合路径。
- 对未支持的模式保留原源码或明确报错，具体行为由对应的转换契约定义。

[兼容性参考](docs/compatibility.md) 列出了支持的 CUDA API 和设备端构造。

## Ascend950DT 上的 CUDA Samples 支持情况

2026 年 11 月 30 日（UTC），在 11 月 24 日单安装版复验（38/38 转换、29/38 实机 4/4）基础上，
本次更新修复了此前全部 **9 项**构建/实机失败及 **5 项**多 TU 重复符号问题，在 950DT（CANN 9.1.0）
对全部 **9 项修复 + 5 项多 TU 独立链接 + 6 项 v13.0 回归对照 + v13.4 `localityDomains`**（共 21 个程序）
均完成转换、目标构建与实机连续四次运行（**84/84 全过**）；结合其余 18 项 11 月 24 日已验证通过且未回退的样例，
CUDA Samples v13.0 的 **38/38** 个向量类样例（计算 20 项、运行时 18 项，含 `clock` 演示）均已闭环通过。

| v13.0 结果 | CUDA Samples 样例 | 构建条件或实机判据 |
|---|---|---|
| 4/4 · 计算 | `binaryPartitionCG`, `cdpSimpleQuicksort`, `fp16ScalarProduct`, `reductionMultiBlockCG`, `scalarProd`, `simpleAWBarrier`, `simpleCooperativeGroups`, `simpleTemplates`, `simpleVoteIntrinsics`, `template`, `threadFenceReduction`, `vectorAdd`, `warpAggregatedAtomicsCG` | 按样例构建；`simpleCooperativeGroups` 接入 CANN 9.1 原生 SIMT `printf` 真实输出 `2016` 及 4 组 `120`。 |
| 4/4 · 多 TU 独立链接 | `histogram`, `mergeSort`, `reduction`, `scan`, `sortingNetworks` | 消除 `asc_grid_barrier_*` 重复符号后改为普通独立 `.o` 编译链接，不再需要合并 TU 或共享库绕行。 |
| 4/4 · 运行时 | `cudaCompressibleMemory`, `graphMemoryNodes`, `simpleCallback`, `simpleCudaGraphs`, `simpleMultiCopy`, `simpleMultiGPU`, `simpleOccupancy`, `simpleP2P`, `simpleStreams`, `simpleZeroCopy`, `streamOrderedAllocation`, `streamOrderedAllocationP2P` | 按样例构建（`cudaCompressibleMemory` 两源文件合并编译；Graphs 顺序重放；跨卡 P2P/事件由宿主机协调同步）。 |
| 4/4 · 运行时（环境配置） | `asyncAPI`, `cudaOpenMP`, `simpleMPI` | 依次使用 CANN 采集库和可写的 `ASCIFY_PROFILE_DIR`、OpenMP 单个可见设备、单机两个 MPI 进程。 |
| 4/4 · 内置独立构建 | `shfl_scan` | 使用 `--standalone-device-executable` 构建，核验扫描与积分图结果。 |
| 4/4 · 运行演示 | `clock` | 程序运行完成，周期读数为 0。原样例没有数值断言。 |
| 4/4 · Driver 适配 | `simpleDrvRuntime`, `vectorAddDrv`, `vectorAddMMAP` | 普通独立 `.o` 编译链接；依赖静态转换后的带类型核函数启动桥与转发头文件（`vectorAddMMAP` 已通过双卡 VMM 支持与误差校验）。 |

复验使用的 v13.0 样例提交为 `3f1c5096`（21 项新复验基于本轮干净安装版 `ascify-clang`，其余 18 项沿用 11 月 24 日同机 4/4 记录）。
清单外的 `cdpAdvancedQuicksort` 有两个 CUDA 源文件，均已生成目标代码，目标编译器因不支持的内联类型报错。

| CUDA Samples v13.4（提交 `5443602d`） | 复验结果 |
|---|---|
| `localityDomains` | 构建成功并连续运行四次（4/4），流和分配地址均回查到域 0。程序打印每域 64 个 SM，拆分所得资源的 `smCount = 0`。 |
| `localityDomainsDrv` | 主机 C++ 源码转换成功，目标编译时缺少兼容命名空间及 Driver 类型。 |

### 已知局限（DT 与软仿边界）

- **Driver 二进制加载**：不支持无源码加载/JIT 执行 `.ptx` / `.cubin`；Driver API 样例必须提供 CUDA 源码并静态注册带类型核函数启动桥。
- **设备端动态并发（CDP）**：通过“设备端定长任务队列入队 + 主机侧 `cudaDeviceSynchronize` 重放”软仿，不支持父核在设备端原地阻塞回读子核结果、无界动态扇出及设备端细粒度子流依赖。
- **跨卡 P2P 与异步池**：同卡保持原生流序；因 CANN 9.1 跨设备原生事件边无法推进，跨卡事件等待与内存同步退化为宿主机协调，不支持纯设备侧跨卡原子与按页缺页迁移。
- **VMM / 可压缩内存 / Locality Domains**：通过兼容层账本实现功能语义兼容，不提供 GPU 硬件级零拷贝页表重映射、硬件无损压缩带宽收益或物理多分区隔离。
- **CUDA Graphs**：采用主机用户态拓扑重放与参数快照，不等同于驱动/硬件级整图低延迟下发，不支持设备端动态更新图。
- **片上协作与静态证明边界**：`grid_group::sync` 基于 GM 原子实现，要求网格内所有 block 物理常驻（受占用率裁剪约束）；`clock` 当前返回占位值 0；无法静态证明核函数、线程上界或宏分支的调用按 fail-closed 拒接；图形互操作、硬件纹理滤波及 Tensor Core MMA 等超出 Vector 向量类转译范围。

## 快速开始

需要 CMake 3.16.8+、C++17 编译器、Ninja、匹配的 LLVM/Clang 开发文件，以及用于
解析的 CUDA Toolkit。源码转换本身不需要 GPU 或 NPU；仓库检查和测试需要 Python 3.9+。

```bash
git clone https://github.com/CODEDISON/ascify.git
cd ascify

export LLVM_BUILD_DIR=/path/to/llvm
./build.sh
cmake --install build

mkdir -p .work/examples
ascify_install/bin/ascify-clang examples/vector_add.cu \
  --cuda-path=/path/to/cuda \
  --target-policy=dav-c310-vec \
  --migration-receipt="$PWD/.work/examples/vector_add.receipt.json" \
  -o "$PWD/.work/examples/vector_add.cu.dpp" \
  -- -std=c++17
```

`LLVM_BUILD_DIR` 可以是 LLVM 开发安装目录或构建目录，必须包含 LLVM 与 Clang 的
CMake 配置。安装后的程序会从 `libexec/ascify/clang/<major>/` 查找配套的私有解析资源。自定义布局可显式设置
`--clang-resource-directory`。完整环境准备、结果检查和常见问题请看
[中文使用手册](docs/user-guide.zh-CN.md)。

## 选择转换模式

| 模式 | 选项 | 用途 |
|---|---|---|
| 保守默认模式 | `--target-policy=portable --simt-math=precise` | 默认源码转换策略 |
| 目标 SIMT | `--target-policy=dav-c310-vec` | 目标兼容层及受约束的改写 |
| SIMD+SIMT 混合模式 | 在目标 SIMT 上增加 `--simt-math=fast --target-recipe=dav-3510-rowwise-simd-v1` | 对证明满足要求的逐行算子使用混合实现；选择器未命中时使用整个算子的 SIMT 路径 |

混合模式需要另行构建 `runtime/dav_3510/rowwise/` 中的目标运行库。
支持的 shape、ABI 和验证方法见 [逐行算子转换说明](docs/rowwise-simd-conversion.md)。
源码中的 `CUDA2DPP` 名称与 `.dpp` 输出后缀是保留的 Ascend 兼容命名。

950PR 上，更新后的 OneFlow FP16 Softmax（`392330b`）通过冻结清单全部 1,000 个精度用例。以留存的 A800 计时为基准，两轮完整的 1,000 项计时分别达到 **47.86% 和 47.70%**，低于本次原版对照的 56.04% 和原定的 80% 门槛。每项用例在均分中权重相同。按实际开销累计，20,000 次调度的 ACL 事件计时由原版的 567.56 秒降至 316.01 秒和 346.30 秒。原版在九月测得 92.17%，十一月最初两次复测为 44.40% 和 45.13%。

十一月复测中，RMSNorm plain 和 affine 分别达到 81.53% 和 80.86%。上述 950PR 性能复测使用公开提交 `610b517` 重新生成的 OneFlow 目标头文件；本次更新已修复 `e199603` 阶段的模板与宏展开占用率分析退化，在 950DT 上 `softmax.cuh` / `layer_norm.cuh` / `rms_norm.cuh` 恢复 **3 / 1 / 3** 处 SIMD 混合调度与同壳 SIMT 回退且全部通过 CCEC 目标编译（`rmsnorm_affine_store.cuh` 保持 0 调度契约）。分组结果和数值边界见 [950PR 性能与转换记录](docs/validation-matrix.md#oneflow-fp16-hybrid-on-950pr)。

## 参与开发

```bash
python3 tools/check_repository.py --root .
ASCIFY_BINARY= sh tests/run_release_checks.sh
```

[贡献指南](CONTRIBUTING.md) 说明构建、CLI、安装、真实转换和目标设备验证的分工；
[架构说明](docs/architecture.md) 和 [兼容性参考](docs/compatibility.md) 介绍当前实现与支持范围；
[转换参考](docs/conversion-reference.md) 记录命令行与语义边界；
[发布流程](docs/release-process.md) 说明候选版本和证据要求。

| 目录 | 使用方与职责 |
|---|---|
| `src/` | 转换器本身：Clang 分析、改写规则、命令行与统计 |
| `include/ascify/`、`acl_cub/` | 生成的 Ascend 源码使用的公开兼容头与目标契约 |
| `frontend_compat/` | 转换器解析 CUDA 输入时使用的版本化前端配置 |
| `runtime/` | 生成的混合算子链接的设备实现 |

例如，转换后的 `cudaMalloc` 调用使用 `ascify::cudaMalloc`，由
`<ascify/ascify_cuda_compat.hpp>` 提供。`ascify/` 是公开头文件的路径前缀；
编译生成代码时设置 `-I<安装目录>/include`。转换器自用的 Clang 解析头则安装在
`libexec/ascify/clang/<major>/include`，与公开兼容头分开。

## 许可证与来源

请阅读 [LICENSE](LICENSE) 和 [第三方声明](THIRD_PARTY_NOTICES.md)。带独立许可证
头的文件继续遵循其声明，包括继承的 MIT 许可转换器代码和第三方 CUDA 测试输入。
仓库与安装产物保留原始版权及来源信息。
