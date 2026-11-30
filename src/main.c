#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "csr_matrix.h"
#include "env.h"
#include "methods.h"
#include "utils.h"

#define MAX_ITER 1000000000
#define TOL 1e-12

typedef struct {
    Solver solve;
    const char *label;
    const char *csv_path;
} Method;

static const Method methods[] = {
    [0] = {gauss_jacobi_seq, "SEQUENCIAL", "results/results_seq.csv"}
};

int main(int argc, char *argv[]) {
    if (argc != 1) {
        fprintf(stderr, "Uso: METHOD=0 MATRIX=<id> %s\n", argv[0]);
        return 1;
    }

    int method_id;
    const char *matrix_path;
    if (read_env_selection(&method_id, &matrix_path) != ENV_SELECTION_VALID) {
        return 1;
    }

    const size_t method_count = sizeof(methods) / sizeof(methods[0]);
    if ((size_t)method_id >= method_count || !methods[method_id].solve) {
        fprintf(stderr, "Erro: METHOD=%d não corresponde a um método disponível.\n", method_id);
        return 1;
    }
    const Method *method = &methods[method_id];

    printf("=================================================================\n");
    printf("INICIALIZAÇÃO DO MÉTODO DE GAUSS-JACOBI (%s)\n", method->label);
    printf("=================================================================\n");
    printf("Matriz Alvo: %s | Teto de Iterações: %d\n", matrix_path, MAX_ITER);
    printf("Critério de Parada: Variação máxima entre iterações < %.1e ou limite de iterações\n", TOL);
    fflush(stdout);

    /*
        1. Carregamento e Validação da Matriz Esparsa (Medição de I/O + Construção CSR).
    */
    CSRMatrix A;
    double t_load_start = get_time_sec();
    if (load_matrix_market_csr(matrix_path, &A) != 0) {
        return 1;
    }
    double t_load_end = get_time_sec();
    double load_time  = t_load_end - t_load_start;

    int N = A.num_rows;
    printf("Dimensão: %d x %d | Não-zeros (NNZ): %d\n", N, A.num_cols, A.nnz);
    printf("Tempo de Carregamento (I/O + CSR): %.6f s\n\n", load_time);
    fflush(stdout);

    if (N <= 0) {
        fprintf(stderr, "Erro: dimensão inválida da matriz (N = %d)!\n", N);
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

    if (!b || !x || !next) {
        fprintf(stderr, "Erro de alocação de memória para os vetores!\n");
        free(b);
        free(x);
        free(next);
        free_csr(&A);
        return 1;
    }

    initialize_rhs(&A, b);
    memset(x, 0, n_size * sizeof(double));

    /*
        3. Execução do Benchmark.
    */
    double max_diff = 0.0;
    double t_start = get_time_sec();
    int iterations = method->solve(&A, b, x, next, MAX_ITER, TOL, &max_diff);
    double solver_time = get_time_sec() - t_start;
    int numerical_failure = !isfinite(max_diff);
    double sol_error = numerical_failure ? INFINITY : compute_max_error(x, N);
    double total_flops = (double)iterations * (2.0 * A.nnz + 2.0 * N);
    double mflops = (solver_time > 0.0) ? (total_flops / (solver_time * 1e6)) : 0.0;
    double mean_iter_ms = (iterations > 0) ? ((solver_time / iterations) * 1000.0) : 0.0;

    /*
        4. Exibição dos Resultados.
    */
    const char *status_str = "LIMITE DE ITERAÇÕES";
    if (numerical_failure) {
        status_str = "FALHA NUMÉRICA";
    } else if (max_diff < TOL) {
        status_str = "CONVERGIU";
    }

    printf("\nRESULTADOS (%s)\n", method->label);
    printf("Matriz avaliada: %s\n", matrix_path);
    printf("Status da convergência: %s\n", status_str);
    printf("Dimensão da matriz (N): %d\n", N);
    printf("Elementos não-nulos: %d (Densidade: %.4f%%)\n", A.nnz, ((double)A.nnz / ((double)N * N)) * 100.0);
    printf("Tolerância estipulada: %.1e\n", TOL);
    printf("Iterações executadas: %d / %d\n", iterations, MAX_ITER);
    printf("Variação máxima final (|x-x_old|): %.10e (%.12f)\n", max_diff, max_diff);
    printf("Erro absoluto máx (|x-1|): %.10e (%.12f)\n", sol_error, sol_error);

    printf("\n--- TEMPOS DE EXECUÇÃO ---\n");
    printf("- Tempo de Carregamento (I/O + CSR): %.6f s\n", load_time);
    printf("- Tempo do Solver:                   %.6f s\n", solver_time);
    printf("- Tempo Total (I/O + Solver):        %.6f s\n", load_time + solver_time);
    printf("- Tempo Médio por Iteração:          %.6f ms\n", mean_iter_ms);
    printf("- Throughput Estimado:              %.2f MFlops/s\n\n", mflops);
    fflush(stdout);

    /*
        5. Salvamento dos Resultados em CSV.
    */
    FILE *f_csv = fopen(method->csv_path, "r");
    int write_header = (f_csv == NULL);
    if (f_csv) {
        fclose(f_csv);
    }

    f_csv = fopen(method->csv_path, "a");
    if (f_csv) {
        if (write_header) {
            fprintf(f_csv, "matriz,dimensao,nnz,densidade_pct,repeticoes,iteracoes,max_iter,convergencia,"
                           "tempo_io_csr_s,tempo_solver_medio_s,desvio_padrao_s,tempo_solver_min_s,tempo_solver_max_s,"
                           "tempo_solver_acumulado_s,tempo_total_s,tempo_medio_iter_ms,mflops,residuo_final,erro_max_solucao\n");
        }
        /* Preserva as colunas de estatísticas para os consumidores do CSV. */
        fprintf(f_csv, "%s,%d,%d,%.6f,1,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.10e,%.10e\n",
                matrix_path, N, A.nnz, ((double)A.nnz / ((double)N * N)) * 100.0,
                iterations, MAX_ITER, status_str,
                load_time, solver_time, 0.0, solver_time, solver_time,
                solver_time, load_time + solver_time, mean_iter_ms, mflops, max_diff, sol_error);
        fclose(f_csv);
    }

    /*
        6. Liberação de Recursos.
    */
    free(b);
    free(x);
    free(next);
    free_csr(&A);

    return 0;
}
