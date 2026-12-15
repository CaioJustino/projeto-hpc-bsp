#include <stdlib.h>
#include "benchmark.h"
#include "utils.h"

#ifndef JACOBI_METHOD
#define JACOBI_METHOD 0
#endif

int main(int argc, char **argv) {
    Benchmark run = {0};
    if (prepare_benchmark(&run, JACOBI_METHOD, argc, argv) != 0) {
        free_benchmark(&run);
        return EXIT_FAILURE;
    }

    double diff, scaled_diff;
    SolverTimes times = {0};
    double start = get_time_sec();

#if JACOBI_METHOD == 2
    int iterations = gauss_jacobi_omp_gpu(&run.matrix, run.b, run.x,
                                         run.max_iter, run.tolerance, &diff, &scaled_diff, &times);
#elif JACOBI_METHOD == 3
    int iterations = gauss_jacobi_cuda(&run.matrix, run.b, run.x, run.max_iter,
                                      run.tolerance, &diff, &scaled_diff, &times);
#elif JACOBI_METHOD == 0
    int iterations = gauss_jacobi_seq(&run.matrix, run.b, run.x, run.next,
                                     run.max_iter, run.tolerance, &diff, &scaled_diff);
#else
#error método inválido para o executável sem MPI
#endif

    double solver_time = get_time_sec() - start;
    if (JACOBI_METHOD == METHOD_SEQ) {
        times.compute = solver_time;
    }
    int status = iterations >= 0 && report_benchmark(&run, iterations, diff, scaled_diff,
                                                     solver_time, &times) == 0;
    free_benchmark(&run);
    return status ? EXIT_SUCCESS : EXIT_FAILURE;
}
