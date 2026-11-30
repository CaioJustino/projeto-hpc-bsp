#ifndef METHODS_H
#define METHODS_H

#include "csr_matrix.h"

/* final_diff recebe a maior variação entre iterações ou infinito em caso de falha numérica. */
typedef int (*Solver)(const CSRMatrix *A, const double *b, double *x, double *next,
                      int max_iter, double tol, double *final_diff);

int gauss_jacobi_seq(const CSRMatrix *A, const double *b, double *x, double *next,
                    int max_iter, double tol, double *final_diff);

#endif
