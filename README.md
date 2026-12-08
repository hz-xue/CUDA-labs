# CUDA-labs

CUDA C++ 学习实验，涵盖显存访问、矩阵乘法和单精度 GEMM 优化。

| 实验 | 从这里开始 |
| --- | --- |
| 单精度矩阵乘法 | [SGEMM 实验指南](sgemm/README.md) 包含分块、warp tiling、双缓冲、编译命令和 H100 实测 |
| 矩阵乘法与 A × Aᵀ | [基础矩阵乘法](matrix_multiplication.cu)、[A × Aᵀ](matrix_multiplication_AAT.cu)、[计时程序](benchmark_AAT.cu) |
| 数据传输和缓存 | [数据复制](data_copy.cu)、[异步复制](memcpy_async.cu)、[零拷贝](memcpy_zero_copy.cu)、[L2 缓存](L2_cache.cu) |
