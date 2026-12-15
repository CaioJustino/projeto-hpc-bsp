#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "methods.h"

enum BenchmarkMethod {
    METHOD_SEQ,
    METHOD_MPI_OMP,
    METHOD_OMP_GPU,
    METHOD_CUDA
};

typedef struct {
    enum BenchmarkMethod method;
    const char *matrix_path;
    const char *rhs_path;
    const char *csv_path;
    int extended_csv;
    CSRMatrix matrix;
    double *b;
    double *x;
    double *next;
    int max_iter;
    double tolerance;
    double load_time;
    double rhs_time;
} Benchmark;

int prepare_benchmark(Benchmark *run, enum BenchmarkMethod method, int argc, char **argv);
int report_benchmark(const Benchmark *run, int iterations, double diff, double scaled_diff,
                     double solver_time, const SolverTimes *times);
void free_benchmark(Benchmark *run);

#endif
