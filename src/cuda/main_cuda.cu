#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "csr_matrix.h"
#include "utils.h"

#define CUDA_BLOCK_SIZE 256

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err = (call);                                                     \
        if (err != cudaSuccess) {                                                     \
            fprintf(stderr, "Erro CUDA em %s:%d -> %s\n",                             \
                    __FILE__, __LINE__, cudaGetErrorString(err));                     \
            exit(EXIT_FAILURE);                                                       \
        }                                                                             \
    } while (0)



/*
    * Kernel gauss_jacobi_kernel: Calcula uma iteração de Gauss-Jacobi (1 thread por linha)
      e realiza a redução parcial por bloco da variação máxima e do fator de escala.
*/
__global__ void gauss_jacobi_kernel(int N, const int *row_ptr, const int *col_idx,
                                    const double *values, const double *diag,
                                    const double *b, const double *x, double *next,
                                    double *block_diff, double *block_scale) {
    __shared__ double s_diff[CUDA_BLOCK_SIZE];
    __shared__ double s_scale[CUDA_BLOCK_SIZE];

    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    double local_diff  = 0.0;
    double local_scale = 1.0;

    if (i < N) {
        double sum = 0.0;
        int start  = row_ptr[i];
        int end    = row_ptr[i + 1];

        for (int k = start; k < end; k++) {
            int j = col_idx[k];
            if (i != j) {
                sum += values[k] * x[j];
            }
        }

        double val = (b[i] - sum) / diag[i];
        next[i]    = val;

        double diff  = fabs(val - x[i]);
        double abs_v = fabs(val);
        local_diff   = isnan(diff) ? INFINITY : diff;
        local_scale  = isnan(abs_v) ? INFINITY : (abs_v > 1.0 ? abs_v : 1.0);
    }

    s_diff[tid]  = local_diff;
    s_scale[tid] = local_scale;
    __syncthreads();

    /* Redução em árvore na memória compartilhada do bloco */
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_diff[tid + stride] > s_diff[tid]) {
                s_diff[tid] = s_diff[tid + stride];
            }
            if (s_scale[tid + stride] > s_scale[tid]) {
                s_scale[tid] = s_scale[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_diff[blockIdx.x]  = s_diff[0];
        block_scale[blockIdx.x] = s_scale[0];
    }
}

/*
    * Kernel reduce_stats_kernel: Consolida as reduções parciais de todos os blocos em um único par.
*/
__global__ void reduce_stats_kernel(const double *block_diff, const double *block_scale,
                                    int n_blocks, double *out_stats) {
    __shared__ double s_diff[CUDA_BLOCK_SIZE];
    __shared__ double s_scale[CUDA_BLOCK_SIZE];

    int tid = threadIdx.x;
    double local_diff  = 0.0;
    double local_scale = 1.0;

    for (int idx = tid; idx < n_blocks; idx += blockDim.x) {
        if (block_diff[idx] > local_diff) {
            local_diff = block_diff[idx];
        }
        if (block_scale[idx] > local_scale) {
            local_scale = block_scale[idx];
        }
    }

    s_diff[tid]  = local_diff;
    s_scale[tid] = local_scale;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_diff[tid + stride] > s_diff[tid]) {
                s_diff[tid] = s_diff[tid + stride];
            }
            if (s_scale[tid + stride] > s_scale[tid]) {
                s_scale[tid] = s_scale[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_stats[0] = s_diff[0];
        out_stats[1] = s_scale[0];
    }
}

/*
    * Função gauss_jacobi_cuda: Gerencia a memória na GPU e executa os kernels CUDA de Gauss-Jacobi.

    * Parâmetros:
        - A: Ponteiro para a matriz esparsa CSR no host.
        - b: Vetor de termos independentes no host.
        - x: Vetor solução inicial (atualizado com o resultado copiado da GPU).
        - max_iter: Número máximo de iterações permitidas.
        - tol: Tolerância da variação escalada.
        - final_diff: Ponteiro de saída com a maior variação absoluta entre iterações.
        - final_scaled_diff: Ponteiro de saída com a variação escalada.
        - transfer_time_out: Ponteiro de saída com o tempo de alocação e transferência CPU <-> GPU.
        - solver_time_out: Ponteiro de saída com o tempo do laço computacional na GPU.

    * Retorna:
        - Quantidade total de iterações executadas.
*/
int gauss_jacobi_cuda(const CSRMatrix *A, const double *b, double *x,
                      int max_iter, double tol, double *final_diff,
                      double *final_scaled_diff, double *transfer_time_out,
                      double *solver_time_out) {
    int N        = A->num_rows;
    int nnz      = A->nnz;
    int grid_dim = (N + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE;

    int *d_row_ptr    = NULL;
    int *d_col_idx    = NULL;
    double *d_values  = NULL;
    double *d_diag    = NULL;
    double *d_b       = NULL;
    double *d_x       = NULL;
    double *d_next    = NULL;
    double *d_blk_dif = NULL;
    double *d_blk_scl = NULL;
    double *d_stats   = NULL;

    /*
        1. Alocação na GPU e transferência Host -> Device (CPU para GPU).
    */
    double t_h2d_start = get_time_sec();

    CUDA_CHECK(cudaMalloc((void **)&d_row_ptr, (size_t)(N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_col_idx, (size_t)nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_values,  (size_t)nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_diag,    (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_b,       (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_x,       (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_next,    (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_blk_dif, (size_t)grid_dim * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_blk_scl, (size_t)grid_dim * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_stats,   2 * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, A->row_ptr, (size_t)(N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, A->col_idx, (size_t)nnz * sizeof(int),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values,  A->values,  (size_t)nnz * sizeof(double),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_diag,    A->diag,    (size_t)N * sizeof(double),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b,       b,          (size_t)N * sizeof(double),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       x,          (size_t)N * sizeof(double),      cudaMemcpyHostToDevice));

    double transfer_h2d = get_time_sec() - t_h2d_start;

    /*
        2. Laço iterativo com kernels CUDA e troca direta de ponteiros na GPU.
    */
    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    double h_stats[2]  = {0.0, 1.0};
    int iter           = 0;

    double t_solver_start = get_time_sec();
    while (iter < max_iter) {
        gauss_jacobi_kernel<<<grid_dim, CUDA_BLOCK_SIZE>>>(
            N, d_row_ptr, d_col_idx, d_values, d_diag, d_b, d_x, d_next, d_blk_dif, d_blk_scl
        );
        CUDA_CHECK(cudaGetLastError());

        reduce_stats_kernel<<<1, CUDA_BLOCK_SIZE>>>(d_blk_dif, d_blk_scl, grid_dim, d_stats);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(h_stats, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost));

        double *tmp = d_x;
        d_x         = d_next;
        d_next      = tmp;
        iter++;

        max_diff     = h_stats[0];
        double scale = h_stats[1];
        scaled_diff  = isfinite(max_diff) ? (max_diff / scale) : INFINITY;

        if (!isfinite(scaled_diff) || (tol > 0.0 && scaled_diff < tol)) {
            break;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    *solver_time_out = get_time_sec() - t_solver_start;

    /*
        3. Transferência final Device -> Host (GPU para CPU) e liberação da memória da GPU.
    */
    double t_d2h_start = get_time_sec();
    CUDA_CHECK(cudaMemcpy(x, d_x, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost));
    double transfer_d2h = get_time_sec() - t_d2h_start;

    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_diag));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_blk_dif));
    CUDA_CHECK(cudaFree(d_blk_scl));
    CUDA_CHECK(cudaFree(d_stats));

    *transfer_time_out = transfer_h2d + transfer_d2h;
    *final_diff        = max_diff;
    *final_scaled_diff = scaled_diff;
    return iter;
}

int main(int argc, char *argv[]) {
    int matrix_id;
    const char *matrix_path;
    if (select_matrix_input(argc, argv, &matrix_id, &matrix_path) != 0) {
        return 1;
    }

    int max_iter = get_env_int("MAX_ITER", DEFAULT_MAX_ITER);
    double tol   = get_env_double("TOL", DEFAULT_TOL);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("=================================================================\n");
    printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (CUDA NATIVO - GPU)\n");
    printf("=================================================================\n");
    printf("Matriz Alvo: %s | GPU: %s\n", matrix_path, prop.name);
    fflush(stdout);

    /*
        1. Carregamento e Validação da Matriz Esparsa.
    */
    CSRMatrix A;
    double t_load_start = get_time_sec();
    if (load_matrix_market_csr(matrix_path, &A) != 0) {
        return 1;
    }
    double load_time = get_time_sec() - t_load_start;

    int N = A.num_rows;
    if (N <= 0 || A.num_cols != N) {
        fprintf(stderr, "Erro: a matriz deve ser quadrada e não vazia (%d x %d).\n", N, A.num_cols);
        free_csr(&A);
        return 1;
    }

    for (int i = 0; i < N; i++) {
        if (fabs(A.diag[i]) < 1e-15) {
            fprintf(stderr, "Erro: Elemento zero na diagonal na linha %d.\n", i);
            free_csr(&A);
            return 1;
        }
    }

    /*
        2. Alocação dos Vetores e Inicialização Determinística do Vetor b.
    */
    size_t n_size = (size_t)N;
    double *b     = (double *)malloc(n_size * sizeof(double));
    double *x     = (double *)calloc(n_size, sizeof(double));
    int exit_code = 1;

    if (!b || !x) {
        fprintf(stderr, "Erro de alocação de memória para os vetores.\n");
        free(b);
        free(x);
        free_csr(&A);
        return 1;
    }

    initialize_rhs(N, b);

    /*
        3. Execução do Solver CUDA.
    */
    double max_diff      = 0.0;
    double scaled_diff   = 0.0;
    double transfer_time = 0.0;
    double solver_time   = 0.0;

    int iterations = gauss_jacobi_cuda(&A, b, x, max_iter, tol,
                                       &max_diff, &scaled_diff,
                                       &transfer_time, &solver_time);

    double residual = isfinite(scaled_diff) ? compute_residual_inf(&A, x, b) : INFINITY;

    /*
        4. Exibição do Relatório e Salvamento em CSV.
    */
    BenchmarkResult res;
    res.method_name   = "CUDA";
    res.matrix_path   = matrix_path;
    res.n             = N;
    res.nnz           = A.nnz;
    res.mpi_procs     = 1;
    res.omp_threads   = CUDA_BLOCK_SIZE;
    res.iterations    = iterations;
    res.max_iter      = max_iter;
    res.tol           = tol;
    res.max_diff      = max_diff;
    res.scaled_diff   = scaled_diff;
    res.residual      = residual;
    res.load_time     = load_time;
    res.transfer_time = transfer_time;
    res.comm_time     = 0.0;
    res.solver_time   = solver_time;

    print_benchmark_report(&res);
    if (save_benchmark_csv("results/results_cuda.csv", &res) == 0) {
        exit_code = 0;
    }

    free(b);
    free(x);
    free_csr(&A);
    return exit_code;
}