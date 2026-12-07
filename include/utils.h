#ifndef UTILS_H
#define UTILS_H

#ifdef __cplusplus
extern "C" {
#endif

#define DEFAULT_MAX_ITER 1000000000
#define DEFAULT_TOL      1e-12



/*
    * Estrutura BenchmarkResult: Consolida as métricas de convergência e tempo de uma execução.

    * Campos:
        - method_name: Nome do paradigma avaliado (ex: SEQUENCIAL, MPI+OPENMP, OPENMP_GPU, CUDA).
        - matrix_path: Caminho da matriz A utilizada na pasta data/.
        - n: Dimensão da matriz quadrada (N).
        - nnz: Quantidade de elementos armazenados no formato CSR.
        - mpi_procs: Quantidade de processos MPI (1 para versões não distribuídas).
        - omp_threads: Quantidade de threads OpenMP ou tamanho do bloco CUDA.
        - iterations: Quantidade de iterações executadas até a parada.
        - max_iter: Teto máximo de iterações configurado.
        - tol: Tolerância estipulada para a variação escalada.
        - max_diff: Variação máxima absoluta ||x^(k+1) - x^(k)||_inf na última iteração.
        - scaled_diff: Variação escalada ||x^(k+1) - x^(k)||_inf / max(1, ||x^(k+1)||_inf).
        - residual: Norma infinita do resíduo real ||Ax - b||_inf.
        - load_time: Tempo de leitura do arquivo .mtx e montagem da estrutura CSR (s).
        - transfer_time: Tempo de transferência CPU <-> GPU (s, 0.0 em execuções de CPU).
        - comm_time: Tempo gasto em comunicação coletiva MPI (s, 0.0 nas demais versões).
        - solver_time: Tempo total do laço iterativo do método de Gauss-Jacobi (s).
*/
typedef struct {
    const char *method_name;
    const char *matrix_path;
    int n;
    int nnz;
    int mpi_procs;
    int omp_threads;
    int iterations;
    int max_iter;
    double tol;
    double max_diff;
    double scaled_diff;
    double residual;
    double load_time;
    double transfer_time;
    double comm_time;
    double solver_time;
} BenchmarkResult;

/*
    * Função get_time_sec: Obtém o tempo atual do sistema em segundos com precisão de nanossegundos.

    * Retorna:
        - Tempo monotônico decorrido em segundos (double).
*/
double get_time_sec(void);

/*
    * Função get_env_int: Lê um parâmetro inteiro opcional de variável de ambiente.

    * Parâmetros:
        - name: Nome da variável de ambiente.
        - default_val: Valor padrão retornado caso a variável não esteja definida.

    * Retorna:
        - Valor inteiro lido (> 0) ou default_val.
*/
int get_env_int(const char *name, int default_val);

/*
    * Função get_env_double: Lê um parâmetro real opcional de variável de ambiente.

    * Parâmetros:
        - name: Nome da variável de ambiente.
        - default_val: Valor padrão retornado caso a variável não esteja definida.

    * Retorna:
        - Valor double lido (>= 0.0) ou default_val.
*/
double get_env_double(const char *name, double default_val);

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
int select_matrix_input(int argc, char *argv[], int *matrix_id, const char **matrix_path);

/*
    * Função print_benchmark_report: Exibe no terminal o relatório padronizado da execução.

    * Parâmetros:
        - res: Ponteiro para a estrutura BenchmarkResult preenchida.
*/
void print_benchmark_report(const BenchmarkResult *res);

/*
    * Função save_benchmark_csv: Grava os resultados da execução em arquivo CSV com trava de escrita.

    * Parâmetros:
        - csv_path: Caminho do arquivo CSV de destino (ex: results/results_seq.csv).
        - res: Ponteiro para a estrutura BenchmarkResult preenchida.

    * Retorna:
        - 0 em caso de sucesso, ou -1 em caso de erro de E/S.
*/
int save_benchmark_csv(const char *csv_path, const BenchmarkResult *res);

#ifdef __cplusplus
}
#endif

#endif