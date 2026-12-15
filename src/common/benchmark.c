#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "benchmark.h"
#include "env.h"
#include "rhs.h"
#include "utils.h"

#define MAX_ITER 1000000000
#define TOL 1e-12

static const struct {
    const char *label;
    const char *csv_path;
} methods[] = {
    [METHOD_SEQ] = {"SEQUENCIAL", "results/results_seq_b.csv"},
    [METHOD_MPI_OMP] = {"MPI + OPENMP", "results/results_mpi_omp.csv"},
    [METHOD_OMP_GPU] = {"OPENMP GPU", "results/results_omp_gpu.csv"},
    [METHOD_CUDA] = {"CUDA", "results/results_cuda.csv"}
};

int prepare_benchmark(Benchmark *run, enum BenchmarkMethod method, int argc, char **argv) {
    if (argc != 1) {
        fprintf(stderr, "Uso: METHOD=%d MATRIX=<id> %s\n", method, argv[0]);
        return -1;
    }

    int requested_method;
    if (read_env_selection(&requested_method, &run->matrix_path, &run->rhs_path) != ENV_SELECTION_VALID) {
        return -1;
    }
    if (requested_method != (int)method) {
        fprintf(stderr, "Erro: METHOD=%d não corresponde a este executável. Use METHOD=%d.\n",
                requested_method, method);
        return -1;
    }
    int fixed_iterations = read_env_fixed_iterations();
    if (fixed_iterations < 0) {
        return -1;
    }
    run->method = method;
    const char *csv_override = getenv("RESULT_CSV");
    if (csv_override && !*csv_override) {
        fprintf(stderr, "Erro: RESULT_CSV deve indicar um caminho.\n");
        return -1;
    }
    run->csv_path = csv_override ? csv_override : methods[method].csv_path;
    run->extended_csv = method != METHOD_SEQ || strcmp(run->csv_path, methods[METHOD_SEQ].csv_path) != 0;
    run->max_iter = fixed_iterations ? fixed_iterations : MAX_ITER;
    run->tolerance = fixed_iterations ? 0.0 : TOL;

    printf("GAUSS-JACOBI (%s)\n", methods[method].label);
    printf("Matriz alvo: %s | Vetor b: %s\n", run->matrix_path, run->rhs_path);
    if (fixed_iterations) {
        printf("Critério de parada: %d iterações fixas\n", fixed_iterations);
    } else {
        printf("Critério de parada: variação escalada < %.1e ou %d iterações\n",
               run->tolerance, run->max_iter);
    }
    fflush(stdout);

    CSRMatrix *matrix = &run->matrix;
    double start = get_time_sec();
    if (load_matrix_market_csr(run->matrix_path, matrix) != 0) {
        return -1;
    }
    run->load_time = get_time_sec() - start;

    int n = matrix->num_rows;
    if (n <= 0 || matrix->num_cols != n) {
        fprintf(stderr, "Erro: a matriz deve ser quadrada e não vazia (%d x %d).\n", n, matrix->num_cols);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (!isfinite(matrix->diag[i]) || fabs(matrix->diag[i]) < 1e-15) {
            fprintf(stderr, "Erro: elemento inválido na diagonal na linha %d.\n", i);
            return -1;
        }
    }

    run->b = malloc((size_t)n * sizeof(*run->b));
    run->x = calloc((size_t)n, sizeof(*run->x));
    int needs_host_work_vector = method == METHOD_SEQ || method == METHOD_MPI_OMP;
    if (needs_host_work_vector) {
        run->next = malloc((size_t)n * sizeof(*run->next));
    }
    if (!run->b || !run->x || (needs_host_work_vector && !run->next)) {
        fprintf(stderr, "Erro de alocação de memória para os vetores.\n");
        return -1;
    }

    start = get_time_sec();
    if (load_rhs(run->rhs_path, n, run->b) != 0) {
        return -1;
    }
    run->rhs_time = get_time_sec() - start;
    printf("Dimensão: %d x %d | Entradas no CSR: %d\n", n, n, matrix->nnz);
    fflush(stdout);
    return 0;
}

static void write_csv_path(FILE *file, const char *path) {
    if (!strpbrk(path, ",\"\r\n")) {
        fputs(path, file);
        return;
    }
    fputc('"', file);
    for (; *path; path++) {
        if (*path == '"') {
            fputc('"', file);
        }
        fputc(*path, file);
    }
    fputc('"', file);
}

int report_benchmark(const Benchmark *run, int iterations, double diff, double scaled_diff,
                     double solver_time, const SolverTimes *times) {
    const CSRMatrix *matrix = &run->matrix;
    int n = matrix->num_rows;
    double residual = isfinite(scaled_diff) ? compute_residual_inf(matrix, run->x, run->b) : INFINITY;
    double density = 100.0 * (double)matrix->nnz / ((double)n * n);
    double total_time = run->load_time + run->rhs_time + solver_time;
    double flops = (double)iterations * (2.0 * matrix->nnz + 2.0 * n);
    double mflops = solver_time > 0.0 ? flops / (solver_time * 1e6) : 0.0;
    double mean_iter_ms = iterations > 0 ? 1000.0 * solver_time / iterations : 0.0;

    const char *status = "LIMITE DE ITERAÇÕES";
    if (!isfinite(residual)) {
        status = "FALHA NUMÉRICA";
    } else if (run->tolerance == 0.0) {
        status = "ITERAÇÕES FIXAS";
    } else if (scaled_diff < run->tolerance) {
        status = "CONVERGIU";
    }

    printf("\nRESULTADOS (%s)\n", methods[run->method].label);
    printf("Status da convergência: %s\n", status);
    printf("Iterações executadas: %d / %d\n", iterations, run->max_iter);
    printf("Variação máxima final: %.10e\n", diff);
    printf("Variação escalada final: %.10e\n", scaled_diff);
    printf("Resíduo final (||Ax-b||_inf): %.10e\n", residual);
    printf("Tempo de carregamento (I/O + CSR): %.6f s\n", run->load_time);
    printf("Tempo de leitura do vetor b: %.6f s\n", run->rhs_time);
    printf("Tempo do solver: %.6f s\n", solver_time);
    printf("Tempo total (I/O + solver): %.6f s\n", total_time);
    printf("Tempo médio por iteração: %.6f ms\n", mean_iter_ms);
    printf("Throughput estimado: %.2f MFlops/s\n", mflops);
    if (run->method != METHOD_SEQ) {
        printf("Preparo: %.6f s | Computação: %.6f s | Comunicação: %.6f s\n",
               times->setup, times->compute, times->communication);
        printf("Envio à GPU: %.6f s | Retorno da GPU: %.6f s | Desequilíbrio (máx/média): %.3f\n",
               times->upload, times->download, times->compute_imbalance);
    }
    fflush(stdout);

    FILE *file = fopen(run->csv_path, "a+");
    if (!file) {
        perror(run->csv_path);
        return -1;
    }

    /* A campanha grava um CSV por execução. O bloqueio serve às execuções avulsas. */
    struct flock lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
    long size;
    if (fcntl(fileno(file), F_SETLKW, &lock) == -1 ||
        fseek(file, 0, SEEK_END) != 0 || (size = ftell(file)) == -1) {
        perror(run->csv_path);
        fclose(file);
        return -1;
    }
    static const char columns[] =
        "matriz,vetor_b,dimensao,nnz,densidade_pct,repeticoes,iteracoes,max_iter,convergencia,"
        "tempo_io_csr_s,tempo_leitura_b_s,tempo_solver_medio_s,desvio_padrao_s,tempo_solver_min_s,"
        "tempo_solver_max_s,tempo_solver_acumulado_s,tempo_total_s,tempo_medio_iter_ms,mflops,"
        "variacao_max_final,variacao_escalada_final,residuo_ax_b_inf";
    static const char phase_columns[] =
        ",tempo_preparo_solver_s,tempo_computacao_s,tempo_comunicacao_s,tempo_envio_gpu_s,"
        "tempo_retorno_gpu_s,desequilibrio_calculo";
    char expected[sizeof(columns) + sizeof(phase_columns)];
    snprintf(expected, sizeof(expected), "%s%s\n", columns, run->extended_csv ? phase_columns : "");
    if (size == 0) {
        fputs(expected, file);
    } else {
        char header[sizeof(expected)];
        if (fseek(file, 0, SEEK_SET) != 0 || !fgets(header, sizeof(header), file) ||
            strcmp(header, expected) != 0 || fseek(file, 0, SEEK_END) != 0) {
            fprintf(stderr, "O cabeçalho de '%s' difere do formato desta execução.\n", run->csv_path);
            fclose(file);
            return -1;
        }
    }
    write_csv_path(file, run->matrix_path);
    fputc(',', file);
    write_csv_path(file, run->rhs_path);
    fprintf(file, ",%d,%d,%.6f,1,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                  "%.6f,%.6f,%.6f,%.2f,%.10e,%.10e,%.10e",
            n, matrix->nnz, density, iterations, run->max_iter, status,
            run->load_time, run->rhs_time, solver_time, 0.0, solver_time, solver_time,
            solver_time, total_time, mean_iter_ms, mflops, diff, scaled_diff, residual);
    if (run->extended_csv) {
        fprintf(file, ",%.9f,%.9f,%.9f,%.9f,%.9f,%.6f",
                times->setup, times->compute, times->communication, times->upload, times->download,
                times->compute_imbalance);
    }
    fputc('\n', file);
    int error = ferror(file);
    if (fclose(file) != 0 || error) {
        fprintf(stderr, "Erro ao gravar '%s'.\n", run->csv_path);
        return -1;
    }
    return 0;
}

void free_benchmark(Benchmark *run) {
    free(run->b);
    free(run->x);
    free(run->next);
    free_csr(&run->matrix);
}
