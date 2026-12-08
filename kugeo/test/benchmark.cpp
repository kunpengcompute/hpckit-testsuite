/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <omp.h>
#include <sys/time.h>
#if defined(__AVX512F__) || defined(__AVX512__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#else
#include <arm_neon.h>
#endif
#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#endif
#include "kurtm.h"


static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

template<typename T>
T uniform() {
    static uint64_t s[2] = { 0x41, 0x29837592 };
    const uint64_t s0 = s[0];
    uint64_t s1 = s[1];
    const uint64_t result = s0 + s1;

    s1 ^= s0;
    s[0] = rotl(s0, 55) ^ s1 ^ (s1 << 14); // a, b
    s[1] = rotl(s1, 36); // c

    return result*((1.0/18446744073709551616.0));
}


#define TOT_TIME 10
template<typename T>
double time_func(T func) {
    int it = 1;
    func(); // Warm up
    double st = omp_get_wtime();
    double ed = st;
    while (ed < st + TOT_TIME) {
        for (int i = 0; i < it; ++i)
            func();
        it <<= 1;
        ed = omp_get_wtime();
    }
    return (ed - st) / (it - 1);
}

#define min(x, y) ((x) < (y) ? (x) : (y))
#define ceil(x, y) (((x) + (y) - 1)/(y))
#define index_g(i, j, k, sx, sy) ((i) + (j)*(sx) + (k)*(sy))
#define index_b(i, j, k, sx, sy) (((i)/8)*256 + ((j)/8)*(sx) + ((k)/4)*(sy))

#if defined(__ARM_FEATURE_SME)
int main(int argc, char** argv)__arm_streaming {
#else
int main(int argc, char** argv) {
#endif
    assert(argc == 6);
    int nx = atoi(argv[1]);
    int ny = atoi(argv[2]);
    int nz = atoi(argv[3]);
    int dimension = atoi(argv[4]);
    int radius = atoi(argv[5]);
    int GZ_x = 8, GZ_y = 4, GZ_z = 4;
    int grid_dim_x = ceil(nx, 8)*8 + 2*GZ_x;
    int grid_dim_y = ny + 2*GZ_y;
    int grid_dim_z = nz + 2*GZ_z;
    int n_threads = omp_get_max_threads();
    printf("benchmark configuration:\n");
    printf("	benchmark datatype: double\n");
    printf("	dimension: %d\n", dimension);
    printf("	radius: %d\n", radius);
    printf("	input grid layout: grid\n");
    printf("	output grid layout: grid\n");
    printf("	grid size: %d, %d, %d\n", nx, ny, nz);
    printf("	tile size: [512, 8, 128]\n");
    printf("	number of threads: %d\n", n_threads);
    printf("	brick size: [8, 8, 4]\n");
    printf("	use alignment: True\n");
    printf("\nbegin tests:\n");
    printf("malloc grid...\n");

    double* alpha = (double*)malloc(sizeof(double)*729);
    double* p0 = (double*)aligned_alloc(64, sizeof(double)*grid_dim_x*grid_dim_y*grid_dim_z);
    double* p1 = (double*)aligned_alloc(64, sizeof(double)*grid_dim_x*grid_dim_y*grid_dim_z);

    printf("initalizing input grid...\n");
    for(int i = 0; i < 729; i += 1) {
        alpha[i] = uniform<double>();
    }
    for(int i = 0; i < grid_dim_x*grid_dim_y*grid_dim_z; i += 1) {
        p0[i] = uniform<double>();
    }
    printf("zeroing output grid...\n");
    memset(p1, 0, sizeof(double)*grid_dim_x*grid_dim_y*grid_dim_z);

    kurtm_stencil_factor_t kernel_factor[3] = {KURTM_STENCIL_FACTOR_IMMU, KURTM_STENCIL_FACTOR_IMMU, KURTM_STENCIL_FACTOR_IMMU};
    kurtm_stencil_kernel_t *kernel = NULL;
    if (dimension == 2) {
        kurtm_stencil_direct_t kernel_dircet[3] = {KURTM_STENCIL_DIRECT_ON, KURTM_STENCIL_DIRECT_ON, KURTM_STENCIL_DIRECT_OFF};
        kernel = kurtm_stencil_2dkernel_create(radius, KURTM_STENCIL_TYPE_BOX,
                                               kernel_dircet, kernel_factor,
                                               alpha);
    } else if (dimension == 3) {
        kurtm_stencil_direct_t kernel_dircet[3] = {KURTM_STENCIL_DIRECT_ON, KURTM_STENCIL_DIRECT_ON, KURTM_STENCIL_DIRECT_ON};
        kernel = kurtm_stencil_3dkernel_create(radius, KURTM_STENCIL_TYPE_BOX,
                                               kernel_dircet, kernel_factor,
                                               alpha);
    }

    int dimSize[3] = {nx, ny, nz};
    int dimStep[3] = {1, grid_dim_x, grid_dim_x * grid_dim_y};

    size_t total_elements =
    (size_t)grid_dim_x * grid_dim_y * grid_dim_z;
    size_t offset =(size_t)GZ_x + (size_t)GZ_y * dimStep[1] + (size_t)GZ_z * dimStep[2];
    size_t tensor_bytes = (total_elements - offset) * sizeof(double);

    kurtm_tensor_t *in = kurtm_tensor_create(
        p0 + offset, tensor_bytes, NULL,
        dimSize, dimStep, KURTM_TENSOR_DOUBLE);
    kurtm_tensor_t *ou = kurtm_tensor_create(
        p1 + offset, tensor_bytes, NULL,
        dimSize, dimStep, KURTM_TENSOR_DOUBLE);

    printf("running benchmark...\n");

    double elapsed_time = time_func([&](){
        kurtm_stencil_run(in, ou, kernel);
    });

    printf("run benchmark complete\n");
    printf("	elapsed time: %lfs\n", elapsed_time);
    printf("	bandwidth: %lfGB/s\n", sizeof(double)*nx*ny*nz*2 / (elapsed_time * 1024*1024*1024));
    printf("	FLOPS: %lfGFLOPS\n", 161.0*nx*ny*nz / (elapsed_time * 1024*1024*1024));

    return 0;
}