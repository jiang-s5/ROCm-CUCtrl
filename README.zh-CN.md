# ROCm-CUCtrl（中文简介）

**面向 AMD GPU（ROCm / HIP）的轻量级运行时计算单元（CU）控制器。**

在运行时创建、校验、切换和检查带 CU mask 的 HIP stream —— 安全地、带 readback 校验和分阶段计时 ——
并通过一个小型 CLI 控制已接入的进程。C ABI、纯 C、无第三方依赖、不需要内核改动。

> **CU 分区不保证性能提升。** 本工具只提供"kernel 可以在哪里运行"的控制能力，不会让任何东西变快。
> 在参考 APU 上，compute-bound kernel 在一半 mask 位上慢 2×，bandwidth-bound kernel 不受影响；
> 促使本工具诞生的调度研究（ETRS-001）最终结论为 **NO-GO**（research/negative_results.md）。
> 请用它来构建和测量你自己的策略，而不是当作加速器。

完整文档为英文（README.md、docs/、research/），此处仅给出要点。

## 组成

| 层 | 内容 |
|---|---|
| Core（`libcuctrl.so`） | 能力查询、mask 校验、安全切换序列 *排空 → 创建 → readback 校验 → 提交 → 销毁*、预分配 stream 池（机制 B）、分阶段计时、明确错误码 |
| Shim（`libcuctrl_shim.so`） | 每进程控制通道（Unix socket，仅同用户）与 **安全点**执行器（应用在 kernel 提交之间调用） |
| CLI（`cuctrl`） | `doctor`（含 compute 探针）、`devices`、`list`、`status`、`set`、`reset`、`sham`、`benchmark` |
| Adapter | llama.cpp HIP backend 的 80 行可选补丁：未设置 `CUCTRL_SHIM` 时完全惰性；**不使用 LD_PRELOAD** |

## 已验证环境

Radeon 8060S（gfx1151 APU，20 个 mask 位 = 20 WGP = 40 CU）、ROCm 7.15（HIP 71526333）、
Ubuntu 24.04、llama.cpp `311d4211`（`GGML_HIP=ON`，`GGML_HIP_GRAPHS=OFF`）。
测试：单元 16 / 硬件 39 / 双进程 31 / 双 LLM 44 项全部通过；基准 6 种配置 × 40 次切换，0 失败，输出 bit-identical。

实测（research/experimental_evidence.md）：机制 A 重建 stream **6.6 ms**（p50；create 4.4 + destroy 2.1），
机制 B 预分配池 **0.2 µs**（同步栅栏）/ **9.5 µs**（事件栅栏），每个池条目一次性 ~4.9 ms；
命令→生效 p50 10.6 ms（A）/ 6.1 ms（B）。

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
export LD_LIBRARY_PATH=$PWD/build
./build/cuctrl doctor --probe                      # GPU、runtime、合法 mask 位域、硬件强制性
LD_LIBRARY_PATH=build ./build/cuctrl_worker &      # 一个受管理进程
./build/cuctrl list && ./build/cuctrl set --pid <pid> --mask 0x3ff && ./build/cuctrl status --pid <pid>
```

不需要任何代码的静态进程级 mask：`ROC_GLOBAL_CU_MASK=0x3ff your_app`（runtime 环境变量，未公开文档，
请用 `cuctrl doctor` 核实）。

## 接入自己的 HIP 应用

```c
void *gpu_stream = NULL;
cuctrl_attach_opts_t o = { CUCTRL_MODE_RECREATE, 0, NULL, 0 };
cuctrl_attach(0, &gpu_stream, rebind_callback, my_handle, &o);   // 成功后 *gpu_stream 为已校验的托管 stream
for (;;) {
    launch_on((hipStream_t) gpu_stream);                           // 所有 GPU 工作都用它
    cuctrl_safe_point_dev(0);                                      // 在提交之间调用；空闲时只有一次原子读
}
```

llama.cpp：`scripts/build_llama_adapter.sh <干净的 llama.cpp 目录> gfx1151`，然后以
`CUCTRL_SHIM=…/libcuctrl_shim.so` 启动 `llama-server`，在请求生成期间用 `cuctrl set` 切换。
两台 server 以互斥的半区（`0x3ff` / `0xffc00`）独立切换，输出始终 bit-identical（44/44）。

## 边界

* 只有接入了安全点的应用才能被切换；空闲应用会得到诚实的 `-41 timeout`。
* 机制 A 会销毁旧 stream（需重绑 hipBLAS 等；托管 stream 上不支持 `hipMallocAsync`）；机制 B 需预先确定 mask 集合。
* 仅验证了一款 GPU / 一个 ROCm 版本 / 一个 llama.cpp 提交；仅 Linux；仅同用户控制。
* 历史数据（360 次切换、7.3 ms、8.9 ms、67 ms）来自旧控制机制，不是本工具的性能数据。

许可证：MIT。详见 README.md 与 research/OPEN_SOURCE_AUDIT.md。
