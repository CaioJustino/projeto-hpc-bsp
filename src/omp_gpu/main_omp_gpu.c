#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "csr_matrix.h"
#include "utils.h"



/*
    * Função gauss_jacobi_omp_gpu: Executa o método de Gauss-Jacobi com offloading em GPU via OpenMP.

    * Parâmetros:
        - A: Ponteiro para a matriz esparsa CSR.
        - b: Vetor de termos independentes.
        - x: Vetor solução inicial (atualizado com o resultado final ao término).
        - next: Vetor auxiliar para armazenar os valores da próxima iteração.
        - max_iter: Número máximo de iterações permitidas.
        - tol: Tolerância da variação escalada.
        - final_diff: Ponteiro de saída com a maior variação absoluta entre iterações.
        - final_scaled_diff: Ponteiro de saída com a variação dividida por max(1, ||x||_inf).
        - transfer_time_out: Ponteiro de saída com o tempo de transferência CPU <-> GPU.
        - solver_time_out: Ponteiro de saída com o tempo exclusivo do laço computacional na GPU.

    * Retorna:
        - Quantidade total de iterações executadas.
*/
int gauss_jacobi_omp_gpu(const CSRMatrix *A, const double *b, double *x, double *next,
                         int max_iter, double tol, double *final_diff,
                         double *final_scaled_diff, double *transfer_time_out,
                         double *solver_time_out) {
    int N   = A->num_rows;
    int nnz = A->nnz;

    const int *row_ptr   = A->row_ptr;
    const int *col_idx   = A->col_idx;
    const double *values = A->values;
    const double *diag   = A->diag;

    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    int iter           = 0;

    /*
        1. Transferência inicial Host -> Device (CPU para GPU).
    */
    double t_h2d_start = get_time_sec();
    #pragma omp target enter data \
        map(to: row_ptr[0:N+1], col_idx[0:nnz], values[0:nnz], diag[0:N], b[0:N], x[0:N]) \
        map(alloc: next[0:N])
    double transfer_h2d = get_time_sec() - t_h2d_start;

    /*
        2. Laço iterativo executado integralmente na GPU.
    */
    double t_solver_start = get_time_sec();
    while (iter < max_iter) {
        max_diff = 0.0;

        /* Kernel 1: Cálculo de Gauss-Jacobi e redução da variação máxima */
        #pragma omp target teams distribute parallel for map(tofrom: max_diff) reduction(max:max_diff)
        for (int i = 0; i < N; i++) {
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

            double diff = fabs(val - x[i]);
            if (!(diff >= 0.0)) {
                max_diff = INFINITY;
            } else if (diff > max_diff) {
                max_diff = diff;
            }
        }

        /* Kernel 2: Atualização do vetor x e redução do fator de escala */
        double scale = 1.0;
        #pragma omp target teams distribute parallel for map(tofrom: scale) reduction(max:scale)
        for (int i = 0; i < N; i++) {
            double val = next[i];
            x[i]       = val;

            double abs_x = fabs(val);
            if (!(abs_x >= 0.0)) {
                scale = INFINITY;
            } else if (abs_x > scale) {
                scale = abs_x;
            }
        }
        iter++;

        scaled_diff = isfinite(max_diff) ? (max_diff / scale) : INFINITY;
        if (!isfinite(scaled_diff) || (tol > 0.0 && scaled_diff < tol)) {
            break;
        }
    }
    *solver_time_out = get_time_sec() - t_solver_start;

    /*
        3. Transferência final Device -> Host (GPU para CPU) e liberação na GPU.
    */
    double t_d2h_start = get_time_sec();
    #pragma omp target exit data \
        map(from: x[0:N]) \
        map(delete: row_ptr[0:N+1], col_idx[0:nnz], values[0:nnz], diag[0:N], b[0:N], next[0:N])
    double transfer_d2h = get_time_sec() - t_d2h_start;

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

    int max_iter    = get_env_int("MAX_ITER", DEFAULT_MAX_ITER);
    double tol      = get_env_double("TOL", DEFAULT_TOL);
    int num_devices = omp_get_num_devices();

    printf("=================================================================\n");
    printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (OPENMP OFFLOADING - GPU)\n");
    printf("=================================================================\n");
    printf("Matriz Alvo: %s | Dispositivos GPU: %d\n",
           matrix_path, num_devices);
    if (num_devices == 0) {
        printf("Aviso: nenhuma GPU OpenMP detectada (executando em fallback de CPU).\n");
    }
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
    double *next  = (double *)malloc(n_size * sizeof(double));
    int exit_code = 1;

    if (!b || !x || !next) {
        fprintf(stderr, "Erro de alocação de memória para os vetores.\n");
        goto cleanup;
    }

    initialize_rhs(N, b);

    /*
        3. Execução do Solver com Offloading em GPU.
    */
    double max_diff      = 0.0;
    double scaled_diff   = 0.0;
    double transfer_time = 0.0;
    double solver_time   = 0.0;

    int iterations = gauss_jacobi_omp_gpu(&A, b, x, next, max_iter, tol,
                                          &max_diff, &scaled_diff,
                                          &transfer_time, &solver_time);

    double residual = isfinite(scaled_diff) ? compute_residual_inf(&A, x, b) : INFINITY;

    /*
        4. Exibição do Relatório e Salvamento em CSV.
    */
    BenchmarkResult res = {
        .method_name   = "OPENMP_GPU",
        .matrix_path   = matrix_path,
        .n             = N,
        .nnz           = A.nnz,
        .mpi_procs     = 1,
        .omp_threads   = omp_get_max_threads(),
        .iterations    = iterations,
        .max_iter      = max_iter,
        .tol           = tol,
        .max_diff      = max_diff,
        .scaled_diff   = scaled_diff,
        .residual      = residual,
        .load_time     = load_time,
        .transfer_time = transfer_time,
        .comm_time     = 0.0,
        .solver_time   = solver_time
    };

    print_benchmark_report(&res);
    if (save_benchmark_csv("results/results_omp_gpu.csv", &res) == 0) {
        exit_code = 0;
    }

cleanup:
    free(b);
    free(x);
    free(next);
    free_csr(&A);
    return exit_code;
}