#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "benchmark.h"

/* Aproxima cada corte pelo prefixo de entradas do CSR, com ao menos uma linha por
   processo enquanto houver linhas disponíveis. */
static void split_rows(const CSRMatrix *matrix, int processes, int *rows, int *row_offsets,
                       int *entries, int *entry_offsets) {
    int n = matrix->num_rows;
    int active = processes < n ? processes : n;
    int first = 0;
    for (int rank = 0; rank < processes; rank++) {
        int end = n;
        if (rank + 1 < active) {
            int target = (int)((long long)matrix->nnz * (rank + 1) / active);
            int low = first + 1;
            int high = n - (active - rank - 1);
            while (low < high) {
                int mid = low + (high - low) / 2;
                if (matrix->row_ptr[mid] < target) {
                    low = mid + 1;
                } else {
                    high = mid;
                }
            }
            end = low;
        }
        rows[rank] = end - first;
        row_offsets[rank] = first;
        entries[rank] = matrix->row_ptr[end] - matrix->row_ptr[first];
        entry_offsets[rank] = matrix->row_ptr[first];
        first = end;
    }
}

static int all_ready(int ready) {
    int all;
    MPI_Allreduce(&ready, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return all;
}

static int gauss_jacobi_mpi_omp(Benchmark *run, int rank, int processes,
                               double *final_diff, double *final_scaled_diff, SolverTimes *times) {
    double setup_start = MPI_Wtime();
    int dimensions[] = {run->matrix.num_rows, run->max_iter};
    double tol = run->tolerance;
    MPI_Bcast(dimensions, 2, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&tol, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int n = dimensions[0];
    int max_iter = dimensions[1];
    size_t vector_bytes = (size_t)n * sizeof(double);

    int *rows = malloc((size_t)processes * sizeof(*rows));
    int *row_offsets = malloc((size_t)processes * sizeof(*row_offsets));
    int *entries = malloc((size_t)processes * sizeof(*entries));
    int *entry_offsets = malloc((size_t)processes * sizeof(*entry_offsets));
    CSRMatrix local = {0};
    double *local_b = NULL;
    double *first_vector = run->x;
    double *second_vector = run->next;
    int iterations = -1;

    if (!all_ready(rows && row_offsets && entries && entry_offsets)) {
        if (rank == 0) {
            fprintf(stderr, "Erro de alocação dos cortes da matriz MPI.\n");
        }
        goto cleanup;
    }

    if (rank == 0) {
        split_rows(&run->matrix, processes, rows, row_offsets, entries, entry_offsets);
        int min_entries = entries[0];
        int max_entries = entries[0];
        for (int i = 1; i < processes; i++) {
            if (entries[i] < min_entries) {
                min_entries = entries[i];
            }
            if (entries[i] > max_entries) {
                max_entries = entries[i];
            }
        }
        printf("Processos MPI: %d | Entradas por processo: %d a %d\n",
               processes, min_entries, max_entries);
    }
    MPI_Bcast(rows, processes, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(row_offsets, processes, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(entries, processes, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(entry_offsets, processes, MPI_INT, 0, MPI_COMM_WORLD);

    local.num_rows = rows[rank];
    local.num_cols = n;
    local.nnz = entries[rank];
    int first_row = row_offsets[rank];
    local.row_ptr = malloc(((size_t)local.num_rows + 1) * sizeof(*local.row_ptr));
    local.col_idx = malloc((size_t)local.nnz * sizeof(*local.col_idx));
    local.values = malloc((size_t)local.nnz * sizeof(*local.values));
    local.diag = malloc((size_t)local.num_rows * sizeof(*local.diag));
    local_b = malloc((size_t)local.num_rows * sizeof(*local_b));
    if (rank != 0) {
        first_vector = malloc(vector_bytes);
        second_vector = malloc(vector_bytes);
    }
    int allocated = local.row_ptr && first_vector && second_vector &&
                    (local.nnz == 0 || (local.col_idx && local.values)) &&
                    (local.num_rows == 0 || (local.diag && local_b));
    if (!all_ready(allocated)) {
        if (rank == 0) {
            fprintf(stderr, "Erro de alocação dos dados locais em um processo MPI.\n");
        }
        goto cleanup;
    }

    const CSRMatrix *matrix = &run->matrix;
    MPI_Scatterv(matrix->row_ptr, rows, row_offsets, MPI_INT,
                 local.row_ptr, local.num_rows, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(matrix->col_idx, entries, entry_offsets, MPI_INT,
                 local.col_idx, local.nnz, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(matrix->values, entries, entry_offsets, MPI_DOUBLE,
                 local.values, local.nnz, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(matrix->diag, rows, row_offsets, MPI_DOUBLE,
                 local.diag, local.num_rows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(run->b, rows, row_offsets, MPI_DOUBLE,
                 local_b, local.num_rows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(first_vector, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local.num_rows; i++) {
        local.row_ptr[i] -= entry_offsets[rank];
    }
    local.row_ptr[local.num_rows] = local.nnz;
    double setup_time = MPI_Wtime() - setup_start;

    double *x_old = first_vector;
    double *x_new = second_vector;
    double compute_time = 0.0;
    double communication_time = 0.0;
    *final_diff = 0.0;
    *final_scaled_diff = 0.0;
    iterations = 0;
    while (iterations < max_iter) {
        double diff = 0.0;
        double scale = 1.0;
        double start = MPI_Wtime();
        if (local.num_rows > 0) {
            #pragma omp parallel for schedule(static) reduction(max: diff, scale)
            for (int i = 0; i < local.num_rows; i++) {
                int row = first_row + i;
                double sum = 0.0;
                for (int k = local.row_ptr[i]; k < local.row_ptr[i + 1]; k++) {
                    int column = local.col_idx[k];
                    if (row != column) {
                        sum += local.values[k] * x_old[column];
                    }
                }
                double value = (local_b[i] - sum) / local.diag[i];
                x_new[row] = value;
                double change = fabs(value - x_old[row]);
                diff = fmax(diff, isfinite(change) ? change : INFINITY);
                scale = fmax(scale, fabs(value));
            }
        }
        compute_time += MPI_Wtime() - start;

        start = MPI_Wtime();
        const double local_max[] = {diff, scale};
        double global_max[2];
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, x_new, rows, row_offsets, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allreduce(local_max, global_max, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        communication_time += MPI_Wtime() - start;

        double *previous = x_old;
        x_old = x_new;
        x_new = previous;
        iterations++;
        *final_diff = global_max[0];
        *final_scaled_diff = isfinite(global_max[0]) ? global_max[0] / global_max[1] : INFINITY;
        if (!isfinite(*final_scaled_diff) || (tol > 0.0 && *final_scaled_diff < tol)) {
            break;
        }
    }

    if (rank == 0 && x_old != run->x) {
        memcpy(run->x, x_old, vector_bytes);
    }
    double phase_times[] = {setup_time, compute_time, communication_time};
    double max_times[3], compute_sum;
    MPI_Reduce(phase_times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_time, &compute_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        times->setup = max_times[0];
        times->compute = max_times[1];
        times->communication = max_times[2];
        times->compute_imbalance = compute_sum > 0.0 ? max_times[1] * processes / compute_sum : 0.0;
    }

cleanup:
    free(rows);
    free(row_offsets);
    free(entries);
    free(entry_offsets);
    free_csr(&local);
    free(local_b);
    if (rank != 0) {
        free(first_vector);
        free(second_vector);
    }
    return iterations;
}

int main(int argc, char **argv) {
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        return EXIT_FAILURE;
    }
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int status = EXIT_FAILURE;
    Benchmark run = {0};
    if (!all_ready(provided >= MPI_THREAD_FUNNELED)) {
        if (rank == 0) {
            fprintf(stderr, "O ambiente MPI deve oferecer MPI_THREAD_FUNNELED.\n");
        }
        goto finish;
    }
    if (rank == 0) {
        const char *expected = getenv("EXPECTED_MPI_PROCESSES");
        if (expected && strtol(expected, NULL, 10) != processes) {
            fprintf(stderr, "MPI iniciou %d processo(s), mas a execução declarou %s.\n", processes, expected);
        } else {
            status = prepare_benchmark(&run, METHOD_MPI_OMP, argc, argv) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (status != EXIT_SUCCESS) {
        goto finish;
    }

    SolverTimes times = {0};
    double diff, scaled_diff;
    double start = MPI_Wtime();
    int iterations = gauss_jacobi_mpi_omp(&run, rank, processes, &diff, &scaled_diff, &times);
    double elapsed = MPI_Wtime() - start;
    double solver_time;
    MPI_Reduce(&elapsed, &solver_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        status = iterations >= 0 && report_benchmark(&run, iterations, diff, scaled_diff,
                                                     solver_time, &times) == 0
            ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);

finish:
    free_benchmark(&run);
    MPI_Finalize();
    return status;
}
