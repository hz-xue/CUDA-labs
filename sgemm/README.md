# SGEMM kernels

每个 `.cu` 文件包含一个 kernel 和独立入口，公共测试逻辑位于 `benchmark.cuh`。
均计算行主序矩阵 `C = alpha * A * B + beta * C`。

| 文件 | 实现 | 每个 block 的线程数 |
| --- | --- | --- |
| `sgemm_naive.cu` | 朴素实现 | 32 × 32 |
| `sgemm_coalesce.cu` | 一维线程布局、合并访存 | 1024 |
| `sgemm_coalesce_2D.cu` | 二维线程布局、合并访存 | 32 × 32 |
| `sgemm_sharedMem.cu` | 一维线程布局、共享内存分块 | 1024 |
| `sgemm_sharedMem_2D.cu` | 二维线程布局、共享内存分块 | 32 × 32 |
| `kernel4.cu` | 1D thread tiling，每线程 8 × 1 个结果 | 512 |
| `kernel5.cu` | 2D thread tiling，每线程 8 × 8 个结果 | 256 |
| `kernel5_vectorize.cu` | 每线程搬运 4 个连续标量的实验 | 256 |
| `kernel5_float4.cu` | 显式 float4 全局内存加载，含对齐与尾部回退 | 256 |

三个 kernel5 使用 BM=BN=128，BK=TM=TN=8。修复原始代码写回时遗漏 alpha/beta 的问题。
`kernel5_vectorize` 保留原始标量读取循环，没有显式使用 `float4`；不能仅凭名称认定生成了 128-bit 加载指令，需检查 SASS。

`kernel5_float4` 保持同样的线程映射、共享内存布局和计算循环，只将 A/B 的全局内存读取改为显式 `float4`。共享内存读写和 C 写回仍使用标量。
仅当实际地址满足 16 字节对齐且行内至少剩余 4 个元素时才使用向量读取，其余情况逐元素读取并对越界部分补零。N/K 不能被 4 整除时，部分行会走标量路径；4092 与 4096 均能被 4 整除。
该实验不包含文章 Kernel 6 的 As 转置优化，也不保证比其他版本更快。

## Kernel 6、10 和 11

| 源文件 | 每个 block 的线程数 | 主要对照 |
| --- | ---: | --- |
| [kernel6_AT.cu](kernel6_AT.cu) | 256 | A 搬入共享内存时转置，沿 K 维读取操作数 |
| [kernel6_AT_float4.cu](kernel6_AT_float4.cu) | 256 | 保留 A 的转置布局，引入向量化读写 |
| [kernel10.cu](kernel10.cu) | 128 | warp tiling。当前启用的循环先遍历 K 块内的 `t`，再遍历 4 个输出列子块，每次取 4 个 B；文件中保留了旧循环的注释 |
| [kernel10_reuse_a.cu](kernel10_reuse_a.cu) | 128 | 同样按 `t` 复用 A，先取齐四组共 16 个 B，再更新输出 |
| [kernel11.cu](kernel11.cu) | 128 | 两套 A/B 共享内存沿 K 交替使用。当前版本复用 8 个 A，每次取 4 个 B |
| [kernel11_noreuseA_regMNDoubleBufferring.cu](kernel11_noreuseA_regMNDoubleBufferring.cu) | 128 | 先遍历输出列子块，再遍历 `t`，用两组寄存器交替预取下一步的 A/B |

Kernel 10 和 11 的 block 输出为 128 × 128，每个 warp 负责 64 × 64，K 分块深度为 16。Kernel 11 每个 block 使用 32 KiB 共享内存。设计参考 [Si Böhm 的 SGEMM 优化记录](https://siboehm.com/articles/22/CUDA-MMM)。

## 编译和运行

每个源文件有独立入口。在配有 CUDA Toolkit 的机器上，从仓库根目录运行以下命令。这里的 `sm_90` 对应实验使用的 H100。

```bash
cd sgemm
mkdir -p build
nvcc -O3 -lineinfo -std=c++14 -arch=sm_90 kernel11.cu -o build/kernel11
./build/kernel11 4092 4092 4092
./build/kernel11 4096 4096 4096 10 20 5
```

前三个参数依次为 M、N、K，后三个可选参数为预热次数、每轮启动次数和轮数，默认值为 10、50、5。Windows 下可用 `-o kernel11.exe` 指定可执行文件名。要检查目标 kernel 的向量化指令，可运行 `cuobjdump --dump-sass build/kernel11`。

**尺寸约束。** Kernel 6 的 float4 版以及 Kernel 10、11 实验使用对齐的向量读写，请选择 N 和 K 都能被 4 整除的输入。4092 和 4096 均满足。需要检查任意行宽或不足 4 个元素的尾部时，可使用带标量回退的 `kernel5_float4.cu`。

## 正确性与计时

[benchmark.cuh](benchmark.cuh) 用固定随机种子生成 A、B、初始 C。每个尺寸校验两组系数 `(alpha,beta)=(0.5,0.75)` 和 `(1,0)`，以 CPU double 累加为参考，容差为 `1e-3 + 1e-3 × abs(reference)`。

显式给出尺寸时，程序在计时前最多校验 64 个确定性采样位置，包含首尾元素。无参数时会先全量校验四个小尺寸，包括 `1×1×1` 和奇数行宽；上述受对齐约束的实验可能在这里提前退出，请按示例指定适用尺寸。

CUDA Event 只计 kernel 执行时间。每轮对连续启动取平均，报告各轮中位数、最小值、最大值和 GFLOPS。重复使用相同数据，比较版本时应统一设备、输入、编译选项和运行顺序。

## H100 上的 Kernel 11 对照

设备为 NVIDIA H100 NVL MIG 3g.47gb。每项对照使用临时源码副本，在同一设备交叉运行；每个版本运行 4 次，每次预热 10 次、每轮启动 20 次、共 5 轮。下表为四次运行各自中位数的中位数，单位为毫秒。两个实验的基线分别测量。

| 实验 | 实现 | 4092³ | 4096³ |
| --- | --- | ---: | ---: |
| B 的读取顺序 | 每次取 4 个 B | 8.759 | 8.746 |
| B 的读取顺序 | 先取齐 16 个 B | 8.794 | 8.731 |
| warp 搬运分工 | 128 线程共同搬运 | 8.632 | 8.612 |
| warp 搬运分工 | 两组各 64 线程交错搬运与计算 | 9.435 | 9.432 |

两种 B 读取顺序的耗时差小于 0.5%。按 64 线程分组后，两种尺寸的耗时都增加了约 9%。当前提交的 `kernel11.cu` 使用每次取 4 个 B、128 线程共同搬运的实现。
