#define _POSIX_C_SOURCE 200809L
#include "utils.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>



static const char *matrix_inputs[] = {
    "data/bcsstk21.mtx",
    "data/memplus.mtx",
    "data/add20.mtx",
    "data/thermal2.mtx"
};

static int parse_matrix_id(const char *value, int max_id) {
    if (!value || value[0] < '0' || value[0] > '9') {
        return -1;
    }

    char *end;
    errno = 0;
    long id = strtol(value, &end, 10);
    if (errno == ERANGE || *end != '\0' || id > max_id) {
        return -1;
    }
    return (int)id;
}

static const char *resolve_status_string(const BenchmarkResult *res) {
    if (!isfinite(res->residual) || !isfinite(res->scaled_diff)) {
        return "FALHA NUMÉRICA";
    }
    if (res->tol > 0.0 && res->scaled_diff < res->tol) {
        return "CONVERGIU";
    }
    return "LIMITE DE ITERAÇÕES";
}

/*
    * Função get_time_sec: Obtém o tempo atual do sistema em segundos com precisão de nanossegundos.

    * Retorna:
        - Tempo monotônico decorrido em segundos (double).
*/
double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/*
    * Função get_env_int: Lê um parâmetro inteiro opcional de variável de ambiente.

    * Parâmetros:
        - name: Nome da variável de ambiente.
        - default_val: Valor padrão retornado caso a variável não esteja definida.

    * Retorna:
        - Valor inteiro lido (> 0) ou default_val.
*/
int get_env_int(const char *name, int default_val) {
    const char *val = getenv(name);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char *end;
    long parsed = strtol(val, &end, 10);
    if (*end != '\0' || parsed <= 0) {
        return default_val;
    }
    return (int)parsed;
}

/*
    * Função get_env_double: Lê um parâmetro real opcional de variável de ambiente.

    * Parâmetros:
        - name: Nome da variável de ambiente.
        - default_val: Valor padrão retornado caso a variável não esteja definida.

    * Retorna:
        - Valor double lido (>= 0.0) ou default_val.
*/
double get_env_double(const char *name, double default_val) {
    const char *val = getenv(name);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char *end;
    double parsed = strtod(val, &end);
    if (*end != '\0' || parsed < 0.0) {
        return default_val;
    }
    return parsed;
}

/*
    * Função select_matrix_input: Seleciona uma das 4 matrizes da pasta data/ via argumento ou variável MATRIX (0 a 3).

    * Parâmetros:
        - argc: Contagem de argumentos da linha de comando.
        - argv: Vetor de argumentos da linha de comando.
        - matrix_id: Ponteiro de saída com o ID selecionado (0 a 3).
        - matrix_path: Ponteiro de saída com o caminho da matriz .mtx.

    * Retorna:
        - 0 em caso de seleção válida, ou -1 se inválida.
*/
int select_matrix_input(int argc, char *argv[], int *matrix_id, const char **matrix_path) {
    const int max_id = (int)(sizeof(matrix_inputs) / sizeof(matrix_inputs[0])) - 1;
    const char *raw = (argc >= 2) ? argv[1] : getenv("MATRIX");

    if (!raw) {
        fprintf(stderr, "Uso: MATRIX=<0..%d> %s  (ou: %s <0..%d>)\n", max_id, argv[0], argv[0], max_id);
        return -1;
    }

    int id = parse_matrix_id(raw, max_id);
    if (id < 0) {
        fprintf(stderr, "Erro: matriz '%s' inválida. Use um ID de 0 a %d.\n", raw, max_id);
        return -1;
    }

    *matrix_id   = id;
    *matrix_path = matrix_inputs[id];
    return 0;
}

/*
    * Função print_benchmark_report: Exibe no terminal o relatório padronizado da execução.

    * Parâmetros:
        - res: Ponteiro para a estrutura BenchmarkResult preenchida.
*/
void print_benchmark_report(const BenchmarkResult *res) {
    const char *status_str = resolve_status_string(res);
    double density      = ((double)res->nnz / ((double)res->n * res->n)) * 100.0;
    double total_time   = res->load_time + res->transfer_time + res->solver_time;
    double total_flops  = (double)res->iterations * (2.0 * res->nnz + 2.0 * res->n);
    double mflops       = (res->solver_time > 0.0) ? (total_flops / (res->solver_time * 1e6)) : 0.0;
    double mean_iter_ms = (res->iterations > 0) ? ((res->solver_time / res->iterations) * 1000.0) : 0.0;

    printf("\nRESULTADOS (%s)\n", res->method_name);
    printf("Matriz avaliada: %s\n", res->matrix_path);
    printf("Configuração paralela: %d processo(s) MPI | %d thread(s)/bloco\n",
           res->mpi_procs, res->omp_threads);
    printf("Status da convergência: %s\n", status_str);
    printf("Dimensão da matriz (N): %d | Entradas CSR: %d (Densidade: %.4f%%)\n",
           res->n, res->nnz, density);
    printf("Tolerância estipulada: %.1e | Iterações: %d / %d\n",
           res->tol, res->iterations, res->max_iter);
    printf("Variação máxima final (||x-x_old||_inf): %.10e\n", res->max_diff);
    printf("Variação escalada final: %.10e\n", res->scaled_diff);
    printf("Resíduo final (||Ax-b||_inf): %.10e\n", res->residual);

    printf("\n--- TEMPOS DE EXECUÇÃO ---\n");
    printf("- Tempo de Carregamento (I/O + CSR): %.6f s\n", res->load_time);
    if (res->transfer_time > 0.0) {
        printf("- Tempo de Transferência CPU<->GPU:  %.6f s\n", res->transfer_time);
    }
    if (res->comm_time > 0.0) {
        printf("- Tempo de Comunicação MPI:          %.6f s\n", res->comm_time);
    }
    printf("- Tempo do Solver:                   %.6f s\n", res->solver_time);
    printf("- Tempo Total:                       %.6f s\n", total_time);
    printf("- Tempo Médio por Iteração:          %.6f ms\n", mean_iter_ms);
    printf("- Throughput Estimado:               %.2f MFlops/s\n\n", mflops);
    fflush(stdout);
}

/*
    * Função save_benchmark_csv: Grava os resultados da execução em arquivo CSV com trava de escrita.

    * Parâmetros:
        - csv_path: Caminho do arquivo CSV de destino (ex: results/results_seq.csv).
        - res: Ponteiro para a estrutura BenchmarkResult preenchida.

    * Retorna:
        - 0 em caso de sucesso, ou -1 em caso de erro de E/S.
*/
int save_benchmark_csv(const char *csv_path, const BenchmarkResult *res) {
    FILE *f_csv = fopen(csv_path, "a");
    if (!f_csv) {
        perror(csv_path);
        return -1;
    }

    struct flock csv_lock;
    memset(&csv_lock, 0, sizeof(csv_lock));
    csv_lock.l_type   = F_WRLCK;
    csv_lock.l_whence = SEEK_SET;

    long csv_size;
    if (fcntl(fileno(f_csv), F_SETLKW, &csv_lock) == -1 ||
        fseek(f_csv, 0, SEEK_END) != 0 || (csv_size = ftell(f_csv)) == -1) {
        perror(csv_path);
        fclose(f_csv);
        return -1;
    }

    if (csv_size == 0) {
        fprintf(f_csv, "metodo,matriz,dimensao,nnz,densidade_pct,processos_mpi,threads_omp,"
                       "iteracoes,max_iter,convergencia,tempo_io_csr_s,"
                       "tempo_transferencia_s,tempo_comunicacao_s,tempo_solver_s,tempo_total_s,"
                       "tempo_medio_iter_ms,mflops,variacao_max_final,variacao_escalada_final,residuo_ax_b_inf\n");
    }

    const char *status_str = resolve_status_string(res);
    double density      = ((double)res->nnz / ((double)res->n * res->n)) * 100.0;
    double total_time   = res->load_time + res->transfer_time + res->solver_time;
    double total_flops  = (double)res->iterations * (2.0 * res->nnz + 2.0 * res->n);
    double mflops       = (res->solver_time > 0.0) ? (total_flops / (res->solver_time * 1e6)) : 0.0;
    double mean_iter_ms = (res->iterations > 0) ? ((res->solver_time / res->iterations) * 1000.0) : 0.0;

    fprintf(f_csv, "%s,%s,%d,%d,%.6f,%d,%d,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.10e,%.10e,%.10e\n",
            res->method_name, res->matrix_path, res->n, res->nnz, density,
            res->mpi_procs, res->omp_threads, res->iterations, res->max_iter, status_str,
            res->load_time, res->transfer_time, res->comm_time,
            res->solver_time, total_time, mean_iter_ms, mflops,
            res->max_diff, res->scaled_diff, res->residual);

    int csv_error = ferror(f_csv);
    if (fclose(f_csv) != 0 || csv_error) {
        fprintf(stderr, "Erro ao gravar '%s'.\n", csv_path);
        return -1;
    }
    return 0;
}