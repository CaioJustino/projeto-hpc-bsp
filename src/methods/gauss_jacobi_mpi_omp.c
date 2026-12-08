#include <math.h>
#include <mpi.h>
#include <stdlib.h>
#include "methods.h"

/* Primeira linha do processo p: divide as linhas equilibrando as entradas não-nulas. */
static int first_row(const CSRMatrix *A, int p, int size) {
    if (p >= size) return A->num_rows;
    long long target = (long long)A->nnz * p / size;
    int low = 0, high = A->num_rows;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (A->row_ptr[mid] < target) low = mid + 1;
        else high = mid;
    }
    return low;
}

/*
    * Gauss-Jacobi híbrido (MPI + OpenMP) no modelo BSP.
    * Todos os processos têm A, b e x completos, e cada um calcula um bloco de linhas.
    * Cada iteração é um superpasso:
        1. Computação: as threads calculam as linhas do bloco.
        2. Comunicação: MPI_Allgatherv distribui o novo x.
        3. Sincronização: MPI_Allreduce obtém a variação e a escala globais.
    * Mesmos parâmetros, retorno e critério de parada de gauss_jacobi_seq.
*/
int gauss_jacobi_mpi_omp(const CSRMatrix *A, const double *b, double *x, double *next,
                         int max_iter, double tol, double *final_diff, double *final_scaled_diff) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    if (!counts || !displs) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    for (int p = 0; p < size; p++) {
        displs[p] = first_row(A, p, size);
        counts[p] = first_row(A, p + 1, size) - displs[p];
    }
    const int begin = displs[rank];
    const int end = begin + counts[rank];

    double max_diff = 0.0;
    double scaled_diff = 0.0;
    int iter = 0;

    while (iter < max_iter) {
        double local_diff = 0.0;
        double local_scale = 1.0;

        #pragma omp parallel
        {
            #pragma omp for schedule(static) reduction(max:local_diff)
            for (int i = begin; i < end; i++) {
                double sum = 0.0;

                for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; k++) {
                    int j = A->col_idx[k];
                    if (i != j) {
                        sum += A->values[k] * x[j];
                    }
                }

                next[i] = (b[i] - sum) / A->diag[i];

                double diff = fabs(next[i] - x[i]);
                if (isnan(diff)) diff = INFINITY;
                if (diff > local_diff) local_diff = diff;
            }

            #pragma omp for schedule(static) reduction(max:local_scale)
            for (int i = begin; i < end; i++) {
                x[i] = next[i];
                double abs_x = fabs(x[i]);
                if (abs_x > local_scale) local_scale = abs_x;
            }
        }

        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, x, counts, displs,
                       MPI_DOUBLE, MPI_COMM_WORLD);

        double norms[2] = {local_diff, local_scale};
        MPI_Allreduce(MPI_IN_PLACE, norms, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        iter++;

        max_diff = norms[0];
        scaled_diff = isfinite(max_diff) ? max_diff / norms[1] : INFINITY;
        if (!isfinite(scaled_diff) || (tol > 0.0 && scaled_diff < tol)) {
            break;
        }
    }

    free(counts);
    free(displs);
    *final_diff = max_diff;
    *final_scaled_diff = scaled_diff;
    return iter;
}
