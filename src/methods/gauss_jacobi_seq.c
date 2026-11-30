#include <math.h>
#include "methods.h"

/*
    * Função gauss_jacobi_seq: Executa o método iterativo de Gauss-Jacobi de forma sequencial.

    * Parâmetros:
        - A: Ponteiro para a matriz esparsa CSR.
        - b: Vetor de termos independentes.
        - x: Vetor solução inicial (atualizado com o resultado final ao término).
        - next: Vetor auxiliar para armazenar os valores da próxima iteração.
        - max_iter: Número máximo de iterações permitidas.
        - tol: Tolerância para a parada antecipada (desativada se <= 0.0).
        - final_diff: Maior variação entre iterações ou infinito em caso de falha numérica.

    * Retorna:
        - Quantidade total de iterações executadas.
*/
int gauss_jacobi_seq(const CSRMatrix *A, const double *b, double *x, double *next,
                     int max_iter, double tol, double *final_diff) {
    int N = A->num_rows;
    double max_diff = 0.0;
    int iter = 0;

    while (iter < max_iter) {
        max_diff = 0.0;

        for (int i = 0; i < N; i++) {
            double sum = 0.0;

            for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; k++) {
                int j = A->col_idx[k];
                if (i != j) {
                    sum += A->values[k] * x[j];
                }
            }

            next[i] = (b[i] - sum) / A->diag[i];

            double diff = fabs(next[i] - x[i]);
            if (diff > max_diff) {
                max_diff = diff;
            } else if (isnan(diff)) {
                max_diff = INFINITY;
            }
        }

        for (int i = 0; i < N; i++) {
            x[i] = next[i];
        }
        iter++;

        if (!isfinite(max_diff) || (tol > 0.0 && max_diff < tol)) {
            break;
        }
    }

    *final_diff = max_diff;
    return iter;
}
