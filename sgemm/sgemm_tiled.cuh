#pragma once
#include "benchmark.cuh"
#include <cstdint>

// Vector groups start at a multiple of four columns. Odd row strides
// and partial groups use scalar accesses, including the final C update.
__device__ __forceinline__ bool can_vectorize(const float* p, int count) {
    return count >= 4 && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ float4 load_group(const float* matrix, int rows, int cols,
                                              int row, int col) {
    float4 v = {};
    if (row >= rows || col >= cols) return v;
    const float* p = matrix + row * cols + col;
    if (can_vectorize(p, cols - col)) return *reinterpret_cast<const float4*>(p);
    v.x = p[0];
    if (col + 1 < cols) v.y = p[1];
    if (col + 2 < cols) v.z = p[2];
    if (col + 3 < cols) v.w = p[3];
    return v;
}

template<int BM, int BN, int BK, int TM, int TN>
__global__ void tiled_sgemm(int M, int N, int K, float alpha, const float* A,
                        const float* B, float beta, float* C) {
    constexpr int threads = (BM / TM) * (BN / TN);
    static_assert(BM % TM == 0 && BN % TN == 0 && TN % 4 == 0 && BK % 4 == 0,
                  "incompatible tile dimensions");
    static_assert(BM * BK % (4 * threads) == 0 && BN * BK % (4 * threads) == 0,
                  "tile loads must distribute evenly across threads");
    __shared__ __align__(16) float As[BK][BM], Bs[BK][BN];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int tr = tid / (BN / TN) * TM, tc = tid % (BN / TN) * TN;
    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int offset = 0; offset < BM * BK / 4; offset += threads) {
            int g = offset + tid, r = g / (BK / 4), c = g % (BK / 4) * 4;
            float4 v = load_group(A, M, K, row0 + r, k0 + c);
            As[c][r] = v.x;
            As[c + 1][r] = v.y;
            As[c + 2][r] = v.z;
            As[c + 3][r] = v.w;
        }
        #pragma unroll
        for (int offset = 0; offset < BK * BN / 4; offset += threads) {
            int g = offset + tid, r = g / (BN / 4), c = g % (BN / 4) * 4;
            *reinterpret_cast<float4*>(&Bs[r][c]) = load_group(B, K, N, k0 + r, col0 + c);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            for (int i = 0; i < TM; ++i) a[i] = As[k][tr + i];
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tc + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i) {
        int row = row0 + tr + i;
        for (int j = 0; j < TN; j += 4) {
            int col = col0 + tc + j;
            if (row >= M || col >= N) continue;
            float* p = C + row * N + col;
            if (can_vectorize(p, N - col)) {
                auto out = reinterpret_cast<float4*>(p);
                float4 v = *out;
                v.x = alpha * acc[i][j] + beta * v.x;
                v.y = alpha * acc[i][j+1] + beta * v.y;
                v.z = alpha * acc[i][j+2] + beta * v.z;
                v.w = alpha * acc[i][j+3] + beta * v.w;
                *out = v;
            } else {
                for (int n = 0; n < 4 && col + n < N; ++n)
                    p[n] = alpha * acc[i][j+n] + beta * p[n];
            }
        }
    }
}

template<int BM, int BN, int BK, int TM, int TN>
int measure(int argc, char** argv, const char* name, bool check_small_shapes = true) {
    constexpr int threads = BM / TM * (BN / TN);
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, tiled_sgemm<BM, BN, BK, TM, TN>));
    int active = 0;
    if (threads <= attr.maxThreadsPerBlock)
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active, tiled_sgemm<BM, BN, BK, TM, TN>, threads, 0));
    if (!active) return 77;  // This specialization cannot launch on this device.
    return sgemm_bench::run(argc, argv, name,
        [](sgemm_bench::Shape s, float alpha, const float* A, const float* B, float beta, float* C) {
            dim3 grid((s.n + BN - 1) / BN, (s.m + BM - 1) / BM);
            tiled_sgemm<BM, BN, BK, TM, TN><<<grid, (BM / TM) * (BN / TN)>>>(
                s.m, s.n, s.k, alpha, A, B, beta, C);
        }, check_small_shapes);
}
