#ifndef METHODS_H
#define METHODS_H

#include "csr_matrix.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double setup;
    double compute;
    double communication;
    double upload;
    double download;
    double compute_imbalance;
} SolverTimes;

/* Registra as variações máxima e escalada entre iterações.
   Em caso de falha numérica, ambas recebem infinito. */
typedef int (*Solver)(const CSRMatrix *A, const double *b, double *x, double *next,
                      int max_iter, double tol, double *final_diff, double *final_scaled_diff);

int gauss_jacobi_seq(const CSRMatrix *A, const double *b, double *x, double *next,
                    int max_iter, double tol, double *final_diff, double *final_scaled_diff);

int gauss_jacobi_omp_gpu(const CSRMatrix *A, const double *b, double *x,
                        int max_iter, double tol, double *final_diff, double *final_scaled_diff,
                        SolverTimes *times);

int gauss_jacobi_cuda(const CSRMatrix *A, const double *b, double *x,
                     int max_iter, double tol, double *final_diff, double *final_scaled_diff,
                     SolverTimes *times);

#ifdef __cplusplus
}
#endif

#endif
