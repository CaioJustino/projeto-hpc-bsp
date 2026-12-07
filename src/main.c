#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef USE_MPI
#include <mpi.h>
#include <omp.h>
#endif
#include "csr_matrix.h"
#include "env.h"
#include "methods.h"
#include "rhs.h"
#include "utils.h"

#define MAX_ITER 1000000000
#define TOL 1e-12

typedef struct {
    Solver solve;
    const char *label;
    const char *csv_path;
} Method;

static const Method methods[] = {
#ifdef USE_MPI
    [1] = {gauss_jacobi_mpi_omp, "MPI + OpenMP", "results/results_mpi_omp.csv"}
#else
    [0] = {gauss_jacobi_seq, "SEQUENCIAL", "results/results_seq_b.csv"}
#endif
};

/* Processo atual e totais de processos e threads (0, 1 e 1 no sequencial). */
static int rank = 0;
#ifdef USE_MPI
static int num_procs = 1;
static int num_threads = 1;

/* Envia a matriz lida pelo processo 0 aos demais. */
static void broadcast_matrix(CSRMatrix *A) {
    int dims[3] = {0, 0, 0};
    if (rank == 0) {
        dims[0] = A->num_rows;
        dims[1] = A->num_cols;
        dims[2] = A->nnz;
    }
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        A->num_rows = dims[0];
        A->num_cols = dims[1];
        A->nnz      = dims[2];
        A->row_ptr  = (int *)malloc(((size_t)dims[0] + 1) * sizeof(int));
        A->col_idx  = (int *)malloc((size_t)dims[2] * sizeof(int));
        A->values   = (double *)malloc((size_t)dims[2] * sizeof(double));
        A->diag     = (double *)malloc((size_t)dims[0] * sizeof(double));
        if (!A->row_ptr || !A->col_idx || !A->values || !A->diag) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }
    MPI_Bcast(A->row_ptr, dims[0] + 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(A->col_idx, dims[2], MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(A->values, dims[2], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(A->diag, dims[0], MPI_DOUBLE, 0, MPI_COMM_WORLD);
}
#endif

/* Faz todos os processos adotarem o status de uma leitura feita pelo processo 0. */
static int root_status(int status) {
#ifdef USE_MPI
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    return status;
}

static int run(int argc, char *argv[]) {
    if (argc != 1) {
        fprintf(stderr, "Uso: METHOD=<id> MATRIX=<id> %s\n", argv[0]);
        return 1;
    }

    int method_id;
    const char *matrix_path;
    const char *rhs_path;
    if (read_env_selection(&method_id, &matrix_path, &rhs_path) != ENV_SELECTION_VALID) {
        return 1;
    }

    const size_t method_count = sizeof(methods) / sizeof(methods[0]);
    if ((size_t)method_id >= method_count || !methods[method_id].solve) {
        fprintf(stderr, "Erro: METHOD=%d não corresponde a um método disponível.\n", method_id);
        return 1;
    }
    const Method *method = &methods[method_id];

    if (rank == 0) {
        printf("=================================================================\n");
        printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (%s)\n", method->label);
        printf("=================================================================\n");
        printf("Matriz Alvo: %s | Teto de Iterações: %d\n", matrix_path, MAX_ITER);
        printf("Vetor b: %s\n", rhs_path);
        printf("Critério de Parada: Variação escalada entre iterações < %.1e ou limite de iterações\n", TOL);
        fflush(stdout);
    }

    /*
        1. Carregamento e Validação da Matriz Esparsa (Medição de I/O + Construção CSR).
    */
    CSRMatrix A;
    double t_load_start = get_time_sec();
    if (root_status(rank == 0 ? load_matrix_market_csr(matrix_path, &A) : 0) != 0) {
        return 1;
    }
#ifdef USE_MPI
    broadcast_matrix(&A);
#endif
    double t_load_end = get_time_sec();
    double load_time  = t_load_end - t_load_start;

    int N = A.num_rows;
    if (rank == 0) {
        printf("Dimensão: %d x %d | Entradas no CSR: %d\n", N, A.num_cols, A.nnz);
        printf("Tempo de Carregamento (I/O + CSR): %.6f s\n\n", load_time);
        fflush(stdout);
    }

    if (N <= 0 || A.num_cols != N) {
        fprintf(stderr, "Erro: a matriz deve ser quadrada e não vazia (%d x %d).\n", N, A.num_cols);
        free_csr(&A);
        return 1;
    }

    for (int i = 0; i < N; i++) {
        if (fabs(A.diag[i]) < 1e-15) {
            fprintf(stderr, "Erro: Elemento zero na diagonal na linha %d!\n", i);
            free_csr(&A);
            return 1;
        }
    }

    /*
        2. Alocação e Inicialização dos Vetores.
    */
    size_t n_size = (size_t)N;
    double *b     = (double *)malloc(n_size * sizeof(double));
    double *x     = (double *)malloc(n_size * sizeof(double));
    double *next  = (double *)malloc(n_size * sizeof(double));
    int exit_code = EXIT_FAILURE;

    if (!b || !x || !next) {
        fprintf(stderr, "Erro de alocação de memória para os vetores!\n");
        goto cleanup;
    }

    double rhs_start = get_time_sec();
    if (root_status(rank == 0 ? load_rhs(rhs_path, N, b) : 0) != 0) {
        goto cleanup;
    }
#ifdef USE_MPI
    MPI_Bcast(b, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
    double rhs_time = get_time_sec() - rhs_start;
    memset(x, 0, n_size * sizeof(double));

    /*
        3. Execução do Benchmark.
    */
    double max_diff = 0.0;
    double scaled_diff = 0.0;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    double t_start = get_time_sec();
    int iterations = method->solve(&A, b, x, next, MAX_ITER, TOL, &max_diff, &scaled_diff);
    double solver_time = get_time_sec() - t_start;
#ifdef USE_MPI
    /* O tempo do solver é o do processo mais lento. */
    MPI_Allreduce(MPI_IN_PLACE, &solver_time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    /* Todos têm o mesmo x: apenas o processo 0 relata e grava os resultados. */
    if (rank != 0) {
        exit_code = EXIT_SUCCESS;
        goto cleanup;
    }
    double total_time = load_time + rhs_time + solver_time;
    double residual = isfinite(scaled_diff) ? compute_residual_inf(&A, x, b) : INFINITY;
    double total_flops = (double)iterations * (2.0 * A.nnz + 2.0 * N);
    double mflops = (solver_time > 0.0) ? (total_flops / (solver_time * 1e6)) : 0.0;
    double mean_iter_ms = (iterations > 0) ? ((solver_time / iterations) * 1000.0) : 0.0;

    /*
        4. Exibição dos Resultados.
    */
    const char *status_str = "LIMITE DE ITERAÇÕES";
    if (!isfinite(residual)) {
        status_str = "FALHA NUMÉRICA";
    } else if (scaled_diff < TOL) {
        status_str = "CONVERGIU";
    }

    printf("\nRESULTADOS (%s)\n", method->label);
    printf("Matriz avaliada: %s\n", matrix_path);
    printf("Status da convergência: %s\n", status_str);
    printf("Dimensão da matriz (N): %d\n", N);
#ifdef USE_MPI
    printf("Processos MPI: %d | Threads OpenMP por processo: %d\n", num_procs, num_threads);
#endif
    printf("Entradas no CSR: %d (Densidade: %.4f%%)\n", A.nnz, ((double)A.nnz / ((double)N * N)) * 100.0);
    printf("Tolerância estipulada: %.1e\n", TOL);
    printf("Iterações executadas: %d / %d\n", iterations, MAX_ITER);
    printf("Variação máxima final (||x-x_old||_inf): %.10e\n", max_diff);
    printf("Variação escalada final: %.10e\n", scaled_diff);
    printf("Resíduo final (||Ax-b||_inf): %.10e\n", residual);

    printf("\n--- TEMPOS DE EXECUÇÃO ---\n");
    printf("- Tempo de Carregamento (I/O + CSR): %.6f s\n", load_time);
    printf("- Tempo de Leitura do Vetor b:        %.6f s\n", rhs_time);
    printf("- Tempo do Solver:                   %.6f s\n", solver_time);
    printf("- Tempo Total (I/O + Solver):        %.6f s\n", total_time);
    printf("- Tempo Médio por Iteração:          %.6f ms\n", mean_iter_ms);
    printf("- Throughput Estimado:              %.2f MFlops/s\n\n", mflops);
    fflush(stdout);

    /*
        5. Salvamento dos Resultados em CSV.
    */
    FILE *f_csv = fopen(method->csv_path, "a");
    if (!f_csv) {
        perror(method->csv_path);
        goto cleanup;
    }

    /* Serializa o cabeçalho e a linha quando execuções avulsas compartilham o arquivo. */
    struct flock csv_lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    long csv_size;
    if (fcntl(fileno(f_csv), F_SETLKW, &csv_lock) == -1 ||
        fseek(f_csv, 0, SEEK_END) != 0 || (csv_size = ftell(f_csv)) == -1) {
        perror(method->csv_path);
        fclose(f_csv);
        goto cleanup;
    }
    if (csv_size == 0) {
        fprintf(f_csv, "matriz,vetor_b,dimensao,nnz,densidade_pct,repeticoes,iteracoes,max_iter,convergencia,"
                       "tempo_io_csr_s,tempo_leitura_b_s,tempo_solver_medio_s,desvio_padrao_s,tempo_solver_min_s,"
                       "tempo_solver_max_s,tempo_solver_acumulado_s,tempo_total_s,tempo_medio_iter_ms,mflops,"
                       "variacao_max_final,variacao_escalada_final,residuo_ax_b_inf"
#ifdef USE_MPI
                       ",processos,threads"
#endif
                       "\n");
    }
    fprintf(f_csv, "%s,%s,%d,%d,%.6f,1,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                   "%.6f,%.6f,%.6f,%.2f,%.10e,%.10e,%.10e",
            matrix_path, rhs_path, N, A.nnz, ((double)A.nnz / ((double)N * N)) * 100.0,
            iterations, MAX_ITER, status_str,
            load_time, rhs_time, solver_time, 0.0, solver_time, solver_time,
            solver_time, total_time, mean_iter_ms, mflops, max_diff, scaled_diff, residual);
#ifdef USE_MPI
    fprintf(f_csv, ",%d,%d", num_procs, num_threads);
#endif
    fputc('\n', f_csv);
    int csv_error = ferror(f_csv);
    if (fclose(f_csv) != 0 || csv_error) {
        fprintf(stderr, "Erro ao gravar '%s'.\n", method->csv_path);
        goto cleanup;
    }
    exit_code = EXIT_SUCCESS;

cleanup:
    /*
        6. Liberação de Recursos.
    */
    free(b);
    free(x);
    free(next);
    free_csr(&A);

    return exit_code;
}

int main(int argc, char *argv[]) {
#ifdef USE_MPI
    /* Só a thread principal chama o MPI. */
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "Erro: o MPI não oferece MPI_THREAD_FUNNELED.\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    num_threads = omp_get_max_threads();
#endif
    int status = run(argc, argv);
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return status;
}
