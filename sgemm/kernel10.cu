#include "benchmark.cuh"

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 4;
constexpr int WM = 64;
constexpr int WN = 64;

__global__ void kernel10(int M, int N, int K, float alpha, float *A,
                            float *B, float beta, float *C){
	__shared__ float As[BK][BM], Bs[BK][BN];
	int warpIdx = threadIdx.x / 32;
	int lane = threadIdx.x % 32;
	float threadResult[4][TM][TN] = {0.0f};
	float regM[TM] = {0.0f};
	float regN[TN] = {0.0f};
	for(int k = 0; k < (K + BK - 1) / BK; k++){
		for(int i = 0; i < 4; i++){
			int loadARow = blockIdx.x * BM + 32 * i + threadIdx.x / 4;
			int loadACol = k * BK + threadIdx.x % 4 * 4;
			float4 tmp1 = {}, tmp2 = {};
			if(loadARow < M && loadACol + 3 < K)
				tmp1 = reinterpret_cast<float4*>(&A[loadARow * K + loadACol])[0];
			As[threadIdx.x % 4 * 4][32 * i + threadIdx.x / 4] = tmp1.x;
			As[threadIdx.x % 4 * 4 + 1][32 * i + threadIdx.x / 4] = tmp1.y;
			As[threadIdx.x % 4 * 4 + 2][32 * i + threadIdx.x / 4] = tmp1.z;
			As[threadIdx.x % 4 * 4 + 3][32 * i + threadIdx.x / 4] = tmp1.w;

			int loadBRow = k * BK + i * 4 + threadIdx.x / 32;
			int loadBCol = blockIdx.y * BN + (threadIdx.x % 32) * 4;

			if(loadBRow < K && loadBCol + 3 < N)
				tmp2 = reinterpret_cast<float4*>(&B[loadBRow * N + loadBCol])[0];
			Bs[i * 4 + threadIdx.x / 32][(threadIdx.x % 32) * 4] = tmp2.x;
			Bs[i * 4 + threadIdx.x / 32][(threadIdx.x % 32) * 4 + 1] = tmp2.y;
			Bs[i * 4 + threadIdx.x / 32][(threadIdx.x % 32) * 4 + 2] = tmp2.z;
			Bs[i * 4 + threadIdx.x / 32][(threadIdx.x % 32) * 4 + 3] = tmp2.w;
		}
		__syncthreads();
		

		/*
		for(int i = 0; i < 4; i++){
			int threadRow = warpIdx / 2 * 64 + (lane / 4) * TM;
			int threadCol = warpIdx % 2 * 64 + i * 16 + (lane % 4) * TN;
			for(int t = 0; t < BK; t++){
				for(int m = 0; m < TM; m++){
					regM[m] = As[t][threadRow + m];
				}
				for(int n = 0; n < TN; n++){
					regN[n] = Bs[t][threadCol + n];
				}

				for(int m = 0; m < TM; m++){
					for(int n = 0; n < TN; n++){
						threadResult[i][m][n] += regM[m] * regN[n];
					}
				}
			}
		}*/

		//改为下面的逻辑顺序，先t再i，让A的寄存器驻留

		for(int t = 0; t < BK ; t++){
			int threadRow = warpIdx / 2 * 64 + (lane / 4) * TM;
			for(int m = 0; m < TM; m++){
				regM[m] = As[t][threadRow + m];
			}
			for(int i = 0; i < 4; i++){
				int threadCol = warpIdx % 2 * 64 + i * 16 + (lane % 4) * TN;
				for(int n = 0; n < TN; n++){
					regN[n] = Bs[t][threadCol + n];
                                }

				for(int m = 0; m < TM; m++){
                                        for(int n = 0; n < TN; n++){
                                                threadResult[i][m][n] += regM[m] * regN[n];
                                        }
                                }
			}
		}

		__syncthreads();
	}

	for(int i = 0; i < 4; i++){
		for(int m = 0; m < TM; m++){
			int row = blockIdx.x * BM + warpIdx / 2 * 64 + (lane / 4) * TM + m;
                        int col = blockIdx.y * BN + warpIdx % 2 * 64 + i * 16 + (lane % 4) * TN;

			if(row < M && col + 3 < N){
				float4* tmpC = reinterpret_cast<float4*>(&C[row * N + col]);
				float4 out = tmpC[0];
				out.x = alpha * threadResult[i][m][0] + beta * out.x;
				out.y = alpha * threadResult[i][m][1] + beta * out.y;
				out.z = alpha * threadResult[i][m][2] + beta * out.z;
				out.w = alpha * threadResult[i][m][3] + beta * out.w;

				*tmpC = out;
			}
		}
	}
}

	int main(int argc, char** argv) {
    return sgemm_bench::run(argc, argv, "kernel10",
        [](sgemm_bench::Shape s, float alpha, float* A, float* B, float beta, float* C) {
            dim3 block((BM * BN) / (TM * TN * 4));
            dim3 grid((s.m + BM - 1) / BM, (s.n + BN - 1) / BN);
            kernel10<<<grid, block>>>(s.m, s.n, s.k, alpha, A, B, beta, C);
        });
}
