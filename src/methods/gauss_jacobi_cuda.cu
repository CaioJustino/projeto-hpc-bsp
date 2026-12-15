#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include "methods.h"
#include "utils.h"

static constexpr int threads_per_block = 128;

struct IterationMax {
    double diff;
    double scale;
};

static __device__ IterationMax block_max(IterationMax value) {
    __shared__ IterationMax shared[threads_per_block];
    int thread = threadIdx.x;
    shared[thread] = value;
    __syncthreads();
    for (int stride = threads_per_block / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            shared[thread].diff = fmax(shared[thread].diff, shared[thread + stride].diff);
            shared[thread].scale = fmax(shared[thread].scale, shared[thread + stride].scale);
        }
        __syncthreads();
    }
    return shared[0];
}

static __global__ void jacobi_iteration(CSRMatrix matrix, const double *b, const double *x_old,
                                        double *x_new, IterationMax *partials) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    IterationMax value = {0.0, 1.0};
    if (row < matrix.num_rows) {
        double sum = 0.0;
        for (int k = matrix.row_ptr[row]; k < matrix.row_ptr[row + 1]; k++) {
            int column = matrix.col_idx[k];
            if (column != row) {
                sum += matrix.values[k] * x_old[column];
            }
        }
        double updated = (b[row] - sum) / matrix.diag[row];
        x_new[row] = updated;
        double change = fabs(updated - x_old[row]);
        value.diff = isfinite(change) ? change : INFINITY;
        value.scale = fmax(1.0, fabs(updated));
    }
    IterationMax reduced = block_max(value);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = reduced;
    }
}

static __global__ void reduce_partials(const IterationMax *partials, int count, IterationMax *result) {
    IterationMax value = {0.0, 1.0};
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        value.diff = fmax(value.diff, partials[i].diff);
        value.scale = fmax(value.scale, partials[i].scale);
    }
    IterationMax reduced = block_max(value);
    if (threadIdx.x == 0) {
        *result = reduced;
    }
}

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t error = (call);                                           \
        if (error != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA (%s): %s\n", #call, cudaGetErrorString(error)); \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

int gauss_jacobi_cuda(const CSRMatrix *A, const double *b, double *x,
                     int max_iter, double tol, double *final_diff, double *final_scaled_diff,
                     SolverTimes *times) {
    double start = get_time_sec();
    CSRMatrix device = {A->num_rows, A->num_cols, A->nnz, nullptr, nullptr, nullptr, nullptr};
    double *device_b = nullptr;
    double *x_old = nullptr;
    double *x_new = nullptr;
    IterationMax *partials = nullptr;
    IterationMax *device_max = nullptr;
    size_t n = (size_t)A->num_rows;
    size_t nnz = (size_t)A->nnz;
    size_t vector_bytes = n * sizeof(double);
    int blocks = (A->num_rows - 1) / threads_per_block + 1;
    int iterations = 0;
    int result = -1;
    *final_diff = 0.0;
    *final_scaled_diff = 0.0;

    CUDA_CHECK(cudaMalloc(&device.row_ptr, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&device.col_idx, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&device.values, nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&device.diag, vector_bytes));
    CUDA_CHECK(cudaMalloc(&device_b, vector_bytes));
    CUDA_CHECK(cudaMalloc(&x_old, vector_bytes));
    CUDA_CHECK(cudaMalloc(&x_new, vector_bytes));
    CUDA_CHECK(cudaMalloc(&partials, (size_t)blocks * sizeof(*partials)));
    CUDA_CHECK(cudaMalloc(&device_max, sizeof(*device_max)));
    times->setup = get_time_sec() - start;

    start = get_time_sec();
    CUDA_CHECK(cudaMemcpy(device.row_ptr, A->row_ptr, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device.col_idx, A->col_idx, nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device.values, A->values, nnz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device.diag, A->diag, vector_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, b, vector_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x_old, x, vector_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    times->upload = get_time_sec() - start;

    start = get_time_sec();
    while (iterations < max_iter) {
        jacobi_iteration<<<blocks, threads_per_block>>>(device, device_b, x_old, x_new, partials);
        CUDA_CHECK(cudaGetLastError());
        reduce_partials<<<1, threads_per_block>>>(partials, blocks, device_max);
        CUDA_CHECK(cudaGetLastError());
        IterationMax maxima;
        CUDA_CHECK(cudaMemcpy(&maxima, device_max, sizeof(maxima), cudaMemcpyDeviceToHost));

        double *previous = x_old;
        x_old = x_new;
        x_new = previous;
        iterations++;
        *final_diff = maxima.diff;
        *final_scaled_diff = isfinite(maxima.diff) ? maxima.diff / maxima.scale : INFINITY;
        if (!isfinite(*final_scaled_diff) || (tol > 0.0 && *final_scaled_diff < tol)) {
            break;
        }
    }
    times->compute = get_time_sec() - start;

    start = get_time_sec();
    CUDA_CHECK(cudaMemcpy(x, x_old, vector_bytes, cudaMemcpyDeviceToHost));
    times->download = get_time_sec() - start;
    result = iterations;

cleanup:
    cudaFree(device.row_ptr);
    cudaFree(device.col_idx);
    cudaFree(device.values);
    cudaFree(device.diag);
    cudaFree(device_b);
    cudaFree(x_old);
    cudaFree(x_new);
    cudaFree(partials);
    cudaFree(device_max);
    return result;
}
