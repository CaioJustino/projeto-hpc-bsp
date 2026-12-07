#!/bin/bash
#SBATCH --job-name=gauss_jacobi_mpi_omp
#SBATCH --partition=amd-512
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=output/%j.out
#SBATCH --error=errors/%j.err

set -euo pipefail

# Carrega módulo MPI caso não esteja disponível no ambiente padrão
command -v mpicc >/dev/null 2>&1 || module load openmpi 2>/dev/null || true

make mpi_omp

echo "================================================================="
echo "EXECUÇÃO (HÍBRIDA MPI + OPENMP)"
echo "Início: $(date)"
echo "================================================================="

# Combinações (processos_mpi threads_omp) para escalabilidade forte
ALL_CONFIGS=(
    "1 1"
    "1 4"
    "1 8"
    "2 4"
    "4 4"
    "4 8"
)

# Configurações mais rápidas para a matriz massiva (thermal2 com 155.000 iterações)
FAST_CONFIGS=(
    "4 4"
    "4 8"
)

run_matrix_configs() {
    local mat_id=$1
    local iter_cap=$2
    local tol_val=$3
    shift 3
    local cfgs=("$@")

    for CFG in "${cfgs[@]}"; do
        read -r PROCS THREADS <<< "$CFG"
        export OMP_NUM_THREADS="$THREADS"
        export OMP_PROC_BIND=close
        export OMP_PLACES=cores

        echo ">>> Matriz ID=$mat_id | MPI=$PROCS | OpenMP=$THREADS"
        if [ -n "$iter_cap" ]; then
            MATRIX="$mat_id" MAX_ITER="$iter_cap" TOL="${tol_val:-0.0}" mpirun -np "$PROCS" ./bin/gauss_jacobi_mpi_omp
        else
            MATRIX="$mat_id" mpirun -np "$PROCS" ./bin/gauss_jacobi_mpi_omp
        fi
    done
}

if [ -n "${MATRIX:-}" ]; then
    run_matrix_configs "$MATRIX" "${MAX_ITER:-}" "${TOL:-}" "${ALL_CONFIGS[@]}"
else
    # Matrizes 0, 1 e 2: bateria completa com todas as 6 combinações (~4 min total)
    for ID in 0 1 2; do
        run_matrix_configs "$ID" "" "" "${ALL_CONFIGS[@]}"
    done

    # Matriz 3 (thermal2 - 155.000 iterações): apenas 4x4 e 4x8 (~47 min total)
    run_matrix_configs 3 "${MAX_ITER:-155000}" "${TOL:-0.0}" "${FAST_CONFIGS[@]}"
fi

echo "Fim: $(date)"
