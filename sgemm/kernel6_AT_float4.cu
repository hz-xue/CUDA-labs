#include "sgemm_tiled.cuh"

int main(int argc, char** argv) {
    return measure<128, 128, 8, 8, 8>(argc, argv, "kernel6_AT_float4", argc == 1);
}
