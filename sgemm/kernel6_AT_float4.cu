#include "benchmark.cuh"

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void kernel6(int M, int N, int K, float alpha, float *A,
                            float *B, float beta, float *C){
        __shared__ float Ast[BK][BM], Bs[BK][BN];
        int strideA = 32, strideB = 2;
        float threadResult[TM][TN] = {0.0};
        float regM[TM] = {0.0f};
                float regN[TN] = {0.0f};

                int threadRow = threadIdx.x / (BN / TN) * TM;
                int threadCol = threadIdx.x % (BN / TN) * TN;
        for(int t = 0; t < (K + BK - 1) / BK; t++){
                        int loadARow = blockIdx.x * BM + threadIdx.x * 4 / BK;
                        int loadACol = t * BK + (threadIdx.x * 4) % BK;
			float4 tmp = {}, tmp2 = {};

			if(loadARow < M && loadACol + 3 < K){
                        tmp = reinterpret_cast<float4*>(&A[loadARow * K + loadACol])[0];
			}
			Ast[(threadIdx.x * 4) % BK][threadIdx.x * 4 / BK] = tmp.x;
			Ast[(threadIdx.x * 4) % BK + 1][threadIdx.x * 4 / BK] = tmp.y;
			Ast[(threadIdx.x * 4) % BK + 2][threadIdx.x * 4 / BK] = tmp.z;
			Ast[(threadIdx.x * 4) % BK + 3][threadIdx.x * 4 / BK] = tmp.w;
			

                        int loadBRow = t * BK + threadIdx.x * 4 / BN;
                        int loadBCol = blockIdx.y * BN + (threadIdx.x * 4) % BN;
			if(loadBRow < K && loadBCol + 3 < N){
			tmp2 = reinterpret_cast<float4*>(&B[loadBRow * N + loadBCol])[0];
			}

                        Bs[threadIdx.x * 4 / BN][(threadIdx.x * 4) % BN] = tmp2.x;
			Bs[threadIdx.x * 4 / BN][(threadIdx.x * 4 + 1) % BN] = tmp2.y;
			Bs[threadIdx.x * 4 / BN][(threadIdx.x * 4 + 2) % BN] = tmp2.z;
			Bs[threadIdx.x * 4 / BN][(threadIdx.x * 4 + 3) % BN] = tmp2.w;
                __syncthreads();

                for(int k = 0; k < BK; k++){
                        for(int m = 0; m < TM; m++){
                                regM[m] = Ast[k][threadRow + m];
                        }
                        for(int n = 0; n < TN; n++){
                                regN[n] = Bs[k][threadCol + n];
                        }

                        for(int m = 0; m < TM; m++){
                                for(int n = 0; n < TN; n++){
                                        threadResult[m][n] += regM[m] * regN[n];
                                }
                        }
                }
                __syncthreads();//防止其他thread没算完，该thread就进入下一slice的shared mem修改了
        }

        for(int m = 0; m < TM; m++){
		int row = blockIdx.x * BM + threadRow + m;
		for(int n = 0; n < TN; n+=4){
			int col = blockIdx.y * BN + threadCol + n;
			if(row < M && col < N){
                	float4* tmpC = reinterpret_cast<float4*>(&C[row * N + col]);
			
			float4 out = tmpC[0];
			out.x = alpha * threadResult[m][n] + beta * out.x;
			out.y = alpha * threadResult[m][n + 1] + beta * out.y;
			out.z = alpha * threadResult[m][n + 2] + beta * out.z;
			out.w = alpha * threadResult[m][n + 3] + beta * out.w;

			*tmpC = out;
			}
		}
        }
}

int main(int argc, char** argv) {
    return sgemm_bench::run(argc, argv, "kernel6_AT_float4",
        [](sgemm_bench::Shape s, float alpha, float* A, float* B, float beta, float* C) {
            dim3 block((BM * BN) / (TM * TN));
            dim3 grid((s.m + BM - 1) / BM, (s.n + BN - 1) / BN);
            kernel6<<<grid, block>>>(s.m, s.n, s.k, alpha, A, B, beta, C);
        });
}
