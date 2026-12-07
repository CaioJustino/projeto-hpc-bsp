#ifndef METHODS_H
#define METHODS_H

#include "csr_matrix.h"

/* Registra as variações máxima e escalada entre iterações.
   Em caso de falha numérica, ambas recebem infinito. */
typedef int (*Solver)(const CSRMatrix *A, const double *b, double *x, double *next,
                      int max_iter, double tol, double *final_diff, double *final_scaled_diff);

int gauss_jacobi_seq(const CSRMatrix *A, const double *b, double *x, double *next,
                    int max_iter, double tol, double *final_diff, double *final_scaled_diff);

int gauss_jacobi_mpi_omp(const CSRMatrix *A, const double *b, double *x, double *next,
                         int max_iter, double tol, double *final_diff, double *final_scaled_diff);

#endif
