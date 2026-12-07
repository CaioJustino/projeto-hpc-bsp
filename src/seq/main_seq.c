#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "csr_matrix.h"
#include "utils.h"



/*
    * Função gauss_jacobi_seq: Executa o método iterativo de Gauss-Jacobi de forma sequencial.

    * Parâmetros:
        - A: Ponteiro para a matriz esparsa CSR.
        - b: Vetor de termos independentes.
        - x: Vetor solução inicial (atualizado com o resultado final ao término).
        - next: Vetor auxiliar para armazenar os valores da próxima iteração.
        - max_iter: Número máximo de iterações permitidas.
        - tol: Tolerância da variação escalada (parada antecipada desativada se <= 0.0).
        - final_diff: Ponteiro de saída com a maior variação absoluta entre iterações.
        - final_scaled_diff: Ponteiro de saída com a variação dividida por max(1, ||x||_inf).

    * Retorna:
        - Quantidade total de iterações executadas.
*/
int gauss_jacobi_seq(const CSRMatrix *A, const double *b, double *x, double *next,
                     int max_iter, double tol, double *final_diff, double *final_scaled_diff) {
    int N = A->num_rows;
    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    int iter           = 0;

    while (iter < max_iter) {
        max_diff = 0.0;

        /* 1. Cálculo local de todas as incógnitas da nova iteração */
        for (int i = 0; i < N; i++) {
            double sum = 0.0;

            for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; k++) {
                int j = A->col_idx[k];
                if (i != j) {
                    sum += A->values[k] * x[j];
                }
            }

            next[i] = (b[i] - sum) / A->diag[i];

            double diff = fabs(next[i] - x[i]);
            if (isnan(diff)) {
                max_diff = INFINITY;
            } else if (diff > max_diff) {
                max_diff = diff;
            }
        }

        /* 2. Atualização do vetor solução e cálculo do fator de escala */
        double scale = 1.0;
        for (int i = 0; i < N; i++) {
            x[i] = next[i];
            double abs_x = fabs(x[i]);
            if (isnan(abs_x)) {
                scale = INFINITY;
            } else if (abs_x > scale) {
                scale = abs_x;
            }
        }
        iter++;

        /* 3. Verificação do critério de parada */
        scaled_diff = isfinite(max_diff) ? (max_diff / scale) : INFINITY;
        if (!isfinite(scaled_diff) || (tol > 0.0 && scaled_diff < tol)) {
            break;
        }
    }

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

    printf("=================================================================\n");
    printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (SEQUENCIAL)\n");
    printf("=================================================================\n");
    printf("Matriz Alvo: %s | Teto: %d | Tol: %.1e\n",
           matrix_path, max_iter, tol);
    fflush(stdout);

    /*
        1. Carregamento e Validação da Matriz Esparsa (Medição de I/O + CSR).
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
        3. Execução do Solver Sequencial.
    */
    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    double t_start     = get_time_sec();
    int iterations     = gauss_jacobi_seq(&A, b, x, next, max_iter, tol, &max_diff, &scaled_diff);
    double solver_time = get_time_sec() - t_start;

    double residual = isfinite(scaled_diff) ? compute_residual_inf(&A, x, b) : INFINITY;

    /*
        4. Exibição do Relatório e Salvamento em CSV.
    */
    BenchmarkResult res = {
        .method_name   = "SEQUENCIAL",
        .matrix_path   = matrix_path,
        .n             = N,
        .nnz           = A.nnz,
        .mpi_procs     = 1,
        .omp_threads   = 1,
        .iterations    = iterations,
        .max_iter      = max_iter,
        .tol           = tol,
        .max_diff      = max_diff,
        .scaled_diff   = scaled_diff,
        .residual      = residual,
        .load_time     = load_time,
        .transfer_time = 0.0,
        .comm_time     = 0.0,
        .solver_time   = solver_time
    };

    print_benchmark_report(&res);
    if (save_benchmark_csv("results/results_seq.csv", &res) == 0) {
        exit_code = 0;
    }

cleanup:
    free(b);
    free(x);
    free(next);
    free_csr(&A);
    return exit_code;
}