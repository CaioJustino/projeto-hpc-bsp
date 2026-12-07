#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "csr_matrix.h"
#include "utils.h"



/*
    * Função gauss_jacobi_mpi_omp: Executa o método de Gauss-Jacobi no modelo BSP híbrido (MPI + OpenMP).

    * Parâmetros:
        - local_n: Quantidade de linhas da matriz atribuídas ao processo MPI atual.
        - row_start: Índice global da primeira linha deste processo.
        - local_row_ptr: Deslocamentos locais das linhas no formato CSR.
        - local_col_idx: Índices de coluna locais dos elementos não-nulos.
        - local_values: Valores não-nulos locais da matriz.
        - local_diag: Elementos da diagonal principal das linhas locais.
        - local_b: Fatia local do vetor de termos independentes b.
        - x: Vetor solução global replicado entre os processos (tamanho N).
        - local_next: Vetor auxiliar com as novas aproximações das linhas locais.
        - counts: Quantidade de linhas de cada processo MPI (para MPI_Allgatherv).
        - displs: Deslocamento global das linhas de cada processo (para MPI_Allgatherv).
        - max_iter: Número máximo de iterações permitidas.
        - tol: Tolerância da variação escalada.
        - final_diff: Ponteiro de saída com a maior variação absoluta global.
        - final_scaled_diff: Ponteiro de saída com a variação escalada global.
        - comm_time_out: Ponteiro de saída com o tempo acumulado de comunicação MPI.

    * Retorna:
        - Quantidade total de iterações executadas.
*/
int gauss_jacobi_mpi_omp(int local_n, int row_start, const int *local_row_ptr,
                         const int *local_col_idx, const double *local_values,
                         const double *local_diag, const double *local_b,
                         double *x, double *local_next, const int *counts, const int *displs,
                         int max_iter, double tol, double *final_diff,
                         double *final_scaled_diff, double *comm_time_out) {
    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    double comm_time   = 0.0;
    int iter           = 0;

    while (iter < max_iter) {
        double local_max_diff = 0.0;
        double local_max_x    = 1.0;

        /* 1. Superpasso de Computação Local (paralelizado com OpenMP e escalonamento dinâmico) */
        #pragma omp parallel for schedule(dynamic, 64) reduction(max:local_max_diff, local_max_x)
        for (int i = 0; i < local_n; i++) {
            int global_i = row_start + i;
            double sum   = 0.0;

            for (int k = local_row_ptr[i]; k < local_row_ptr[i + 1]; k++) {
                int j = local_col_idx[k];
                if (global_i != j) {
                    sum += local_values[k] * x[j];
                }
            }

            double val    = (local_b[i] - sum) / local_diag[i];
            local_next[i] = val;

            double diff = fabs(val - x[global_i]);
            if (isnan(diff)) {
                local_max_diff = INFINITY;
            } else if (diff > local_max_diff) {
                local_max_diff = diff;
            }

            double abs_x = fabs(val);
            if (isnan(abs_x)) {
                local_max_x = INFINITY;
            } else if (abs_x > local_max_x) {
                local_max_x = abs_x;
            }
        }

        /* 2. Superpasso de Comunicação e Barreira BSP (Sincronização Global via MPI) */
        double t_comm_start = get_time_sec();

        MPI_Allgatherv(local_next, local_n, MPI_DOUBLE,
                       x, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);

        double local_stats[2]  = {local_max_diff, local_max_x};
        double global_stats[2] = {0.0, 1.0};
        MPI_Allreduce(local_stats, global_stats, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        comm_time += get_time_sec() - t_comm_start;

        max_diff     = global_stats[0];
        double scale = global_stats[1];
        iter++;

        /* 3. Verificação global do critério de parada */
        scaled_diff = isfinite(max_diff) ? (max_diff / scale) : INFINITY;
        if (!isfinite(scaled_diff) || (tol > 0.0 && scaled_diff < tol)) {
            break;
        }
    }

    *final_diff        = max_diff;
    *final_scaled_diff = scaled_diff;
    *comm_time_out     = comm_time;
    return iter;
}

int main(int argc, char *argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int matrix_id         = 0;
    const char *matrix_path = NULL;
    int max_iter          = get_env_int("MAX_ITER", DEFAULT_MAX_ITER);
    double tol            = get_env_double("TOL", DEFAULT_TOL);

    CSRMatrix global_A;
    memset(&global_A, 0, sizeof(global_A));
    double *global_b  = NULL;
    double load_time  = 0.0;
    int N             = 0;
    int total_nnz     = 0;
    int setup_ok      = 1;

    /*
        1. Rank 0 carrega a matriz CSR e inicializa o vetor b, validando os dados.
    */
    if (rank == 0) {
        if (select_matrix_input(argc, argv, &matrix_id, &matrix_path) != 0) {
            setup_ok = 0;
        } else {
            printf("=================================================================\n");
            printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (MPI + OPENMP)\n");
            printf("=================================================================\n");
            printf("Matriz Alvo: %s | Processos: %d | Threads/Proc: %d\n",
                   matrix_path, size, omp_get_max_threads());
            fflush(stdout);

            double t_load_start = get_time_sec();
            if (load_matrix_market_csr(matrix_path, &global_A) != 0) {
                setup_ok = 0;
            }
            load_time = get_time_sec() - t_load_start;

            if (setup_ok) {
                N         = global_A.num_rows;
                total_nnz = global_A.nnz;
                if (N <= 0 || global_A.num_cols != N) {
                    fprintf(stderr, "Erro: a matriz deve ser quadrada e não vazia (%d x %d).\n",
                            N, global_A.num_cols);
                    setup_ok = 0;
                }
            }

            if (setup_ok) {
                for (int i = 0; i < N; i++) {
                    if (fabs(global_A.diag[i]) < 1e-15) {
                        fprintf(stderr, "Erro: Elemento zero na diagonal na linha %d.\n", i);
                        setup_ok = 0;
                        break;
                    }
                }
            }

            if (setup_ok) {
                global_b = (double *)malloc((size_t)N * sizeof(double));
                if (!global_b) {
                    fprintf(stderr, "Erro de alocação para o vetor b global.\n");
                    setup_ok = 0;
                } else {
                    initialize_rhs(N, global_b);
                }
            }
        }
    }

    MPI_Bcast(&setup_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!setup_ok) {
        if (rank == 0) {
            free(global_b);
            free_csr(&global_A);
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&total_nnz, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&max_iter, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&tol, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /*
        2. Particionamento 1D Balanceado por Blocos de Linhas e Distribuição via MPI.
    */
    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));

    int base_rows = N / size;
    int remainder = N % size;
    int offset    = 0;
    for (int r = 0; r < size; r++) {
        counts[r] = base_rows + (r < remainder ? 1 : 0);
        displs[r] = offset;
        offset   += counts[r];
    }

    int local_n   = counts[rank];
    int row_start = displs[rank];

    int *row_lengths = NULL;
    int *nnz_counts  = NULL;
    int *nnz_displs  = NULL;

    if (rank == 0) {
        row_lengths = (int *)malloc((size_t)N * sizeof(int));
        nnz_counts  = (int *)malloc((size_t)size * sizeof(int));
        nnz_displs  = (int *)malloc((size_t)size * sizeof(int));

        for (int i = 0; i < N; i++) {
            row_lengths[i] = global_A.row_ptr[i + 1] - global_A.row_ptr[i];
        }
        for (int r = 0; r < size; r++) {
            int start_r   = displs[r];
            int end_r     = start_r + counts[r];
            nnz_displs[r] = global_A.row_ptr[start_r];
            nnz_counts[r] = global_A.row_ptr[end_r] - global_A.row_ptr[start_r];
        }
    }

    int local_nnz = 0;
    MPI_Scatter(nnz_counts, 1, MPI_INT, &local_nnz, 1, MPI_INT, 0, MPI_COMM_WORLD);

    size_t safe_local_n   = (size_t)(local_n > 0 ? local_n : 1);
    size_t safe_local_nnz = (size_t)(local_nnz > 0 ? local_nnz : 1);

    int *local_row_len = (int *)malloc(safe_local_n * sizeof(int));
    int *local_row_ptr = (int *)calloc((size_t)(local_n + 1), sizeof(int));
    int *local_col_idx = (int *)malloc(safe_local_nnz * sizeof(int));
    double *local_vals = (double *)malloc(safe_local_nnz * sizeof(double));
    double *local_diag = (double *)malloc(safe_local_n * sizeof(double));
    double *local_b    = (double *)malloc(safe_local_n * sizeof(double));
    double *local_next = (double *)malloc(safe_local_n * sizeof(double));
    double *x          = (double *)calloc((size_t)N, sizeof(double));

    MPI_Scatterv(row_lengths, counts, displs, MPI_INT,
                 local_row_len, local_n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(global_A.diag, counts, displs, MPI_DOUBLE,
                 local_diag, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(global_b, counts, displs, MPI_DOUBLE,
                 local_b, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(global_A.col_idx, nnz_counts, nnz_displs, MPI_INT,
                 local_col_idx, local_nnz, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(global_A.values, nnz_counts, nnz_displs, MPI_DOUBLE,
                 local_vals, local_nnz, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_n; i++) {
        local_row_ptr[i + 1] = local_row_ptr[i] + local_row_len[i];
    }

    /* Rank 0 libera a cópia global após distribuir as fatias locais */
    if (rank == 0) {
        free(row_lengths);
        free(nnz_counts);
        free(nnz_displs);
        free(global_b);
        free_csr(&global_A);
    }

    /*
        3. Execução do Solver Híbrido MPI + OpenMP.
    */
    double max_diff    = 0.0;
    double scaled_diff = 0.0;
    double comm_time   = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = get_time_sec();
    int iterations = gauss_jacobi_mpi_omp(local_n, row_start, local_row_ptr, local_col_idx,
                                          local_vals, local_diag, local_b, x, local_next,
                                          counts, displs, max_iter, tol,
                                          &max_diff, &scaled_diff, &comm_time);
    double solver_time = get_time_sec() - t_start;

    /*
        4. Cálculo Distribuído do Resíduo Final ||Ax - b||_inf.
    */
    double local_res = 0.0;
    if (isfinite(scaled_diff)) {
        for (int i = 0; i < local_n; i++) {
            double ax = 0.0;
            for (int k = local_row_ptr[i]; k < local_row_ptr[i + 1]; k++) {
                ax += local_vals[k] * x[local_col_idx[k]];
            }
            double r_i = fabs(ax - local_b[i]);
            if (!isfinite(r_i)) {
                local_res = INFINITY;
                break;
            }
            if (r_i > local_res) {
                local_res = r_i;
            }
        }
    } else {
        local_res = INFINITY;
    }

    double global_res = 0.0;
    MPI_Reduce(&local_res, &global_res, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /*
        5. Exibição e Salvamento dos Resultados (apenas Rank 0).
    */
    int exit_code = 0;
    if (rank == 0) {
        BenchmarkResult res = {
            .method_name   = "MPI+OPENMP",
            .matrix_path   = matrix_path,
            .n             = N,
            .nnz           = total_nnz,
            .mpi_procs     = size,
            .omp_threads   = omp_get_max_threads(),
            .iterations    = iterations,
            .max_iter      = max_iter,
            .tol           = tol,
            .max_diff      = max_diff,
            .scaled_diff   = scaled_diff,
            .residual      = global_res,
            .load_time     = load_time,
            .transfer_time = 0.0,
            .comm_time     = comm_time,
            .solver_time   = solver_time
        };

        print_benchmark_report(&res);
        if (save_benchmark_csv("results/results_mpi_omp.csv", &res) != 0) {
            exit_code = 1;
        }
    }

    /*
        6. Liberação de Recursos.
    */
    free(counts);
    free(displs);
    free(local_row_len);
    free(local_row_ptr);
    free(local_col_idx);
    free(local_vals);
    free(local_diag);
    free(local_b);
    free(local_next);
    free(x);

    MPI_Finalize();
    return exit_code;
}