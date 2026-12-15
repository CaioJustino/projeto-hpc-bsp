#include <math.h>
#include <omp.h>
#include <stdio.h>
#include "methods.h"
#include "utils.h"

int gauss_jacobi_omp_gpu(const CSRMatrix *A, const double *b, double *x,
                        int max_iter, double tol, double *final_diff, double *final_scaled_diff,
                        SolverTimes *times) {
    double start = get_time_sec();
    int device = omp_get_default_device();
    int host = omp_get_initial_device();
    if (device < 0 || device >= omp_get_num_devices()) {
        fprintf(stderr, "OpenMP GPU: nenhum dispositivo disponível para offloading.\n");
        return -1;
    }

    int initial_device;
    #pragma omp target device(device) map(from: initial_device)
    {
        initial_device = omp_is_initial_device();
    }
    if (initial_device) {
        fprintf(stderr, "OpenMP GPU: a região target foi executada no host.\n");
        return -1;
    }

    int n = A->num_rows;
    size_t row_bytes = ((size_t)n + 1) * sizeof(int);
    size_t col_bytes = (size_t)A->nnz * sizeof(int);
    size_t value_bytes = (size_t)A->nnz * sizeof(double);
    size_t vector_bytes = (size_t)n * sizeof(double);
    int *row_ptr = omp_target_alloc(row_bytes, device);
    int *col_idx = omp_target_alloc(col_bytes, device);
    double *values = omp_target_alloc(value_bytes, device);
    double *diag = omp_target_alloc(vector_bytes, device);
    double *rhs = omp_target_alloc(vector_bytes, device);
    double *x_old = omp_target_alloc(vector_bytes, device);
    double *x_new = omp_target_alloc(vector_bytes, device);
    void *buffers[] = {row_ptr, col_idx, values, diag, rhs, x_old, x_new};
    int result = -1;

    if (!row_ptr || !col_idx || !values || !diag || !rhs || !x_old || !x_new) {
        fprintf(stderr, "OpenMP GPU: falha ao alocar buffers no dispositivo.\n");
        goto cleanup;
    }
    times->setup = get_time_sec() - start;

    start = get_time_sec();
    if (omp_target_memcpy(row_ptr, A->row_ptr, row_bytes, 0, 0, device, host) != 0 ||
        omp_target_memcpy(col_idx, A->col_idx, col_bytes, 0, 0, device, host) != 0 ||
        omp_target_memcpy(values, A->values, value_bytes, 0, 0, device, host) != 0 ||
        omp_target_memcpy(diag, A->diag, vector_bytes, 0, 0, device, host) != 0 ||
        omp_target_memcpy(rhs, b, vector_bytes, 0, 0, device, host) != 0 ||
        omp_target_memcpy(x_old, x, vector_bytes, 0, 0, device, host) != 0) {
        fprintf(stderr, "OpenMP GPU: falha ao transferir os dados para o dispositivo.\n");
        goto cleanup;
    }
    times->upload = get_time_sec() - start;

    int iterations = 0;
    *final_diff = 0.0;
    *final_scaled_diff = 0.0;
    start = get_time_sec();
    while (iterations < max_iter) {
        double diff = 0.0;
        double scale = 1.0;
        #pragma omp target teams distribute parallel for device(device) \
            is_device_ptr(row_ptr, col_idx, values, diag, rhs, x_old, x_new) reduction(max: diff, scale)
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
                int column = col_idx[k];
                if (i != column) {
                    sum += values[k] * x_old[column];
                }
            }
            double value = (rhs[i] - sum) / diag[i];
            x_new[i] = value;
            double change = fabs(value - x_old[i]);
            diff = fmax(diff, isfinite(change) ? change : INFINITY);
            scale = fmax(scale, fabs(value));
        }
        double *previous = x_old;
        x_old = x_new;
        x_new = previous;
        iterations++;
        *final_diff = diff;
        *final_scaled_diff = isfinite(diff) ? diff / scale : INFINITY;
        if (!isfinite(*final_scaled_diff) || (tol > 0.0 && *final_scaled_diff < tol)) {
            break;
        }
    }
    times->compute = get_time_sec() - start;

    start = get_time_sec();
    if (omp_target_memcpy(x, x_old, vector_bytes, 0, 0, host, device) != 0) {
        fprintf(stderr, "OpenMP GPU: falha ao transferir a solução para o host.\n");
        goto cleanup;
    }
    times->download = get_time_sec() - start;
    result = iterations;

cleanup:
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) {
        if (buffers[i]) {
            omp_target_free(buffers[i], device);
        }
    }
    return result;
}
