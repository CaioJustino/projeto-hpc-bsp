#!/bin/bash
#SBATCH --job-name=gauss_jacobi_mpi_omp
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=output/%j.out
#SBATCH --error=errors/%j.err

set -e

make mpi data

export METHOD=1
export MATRIX="${MATRIX:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

echo "EXECUÇÃO (MPI + OpenMP)"
echo "- Data/Hora (Início): $(date)"

srun --cpus-per-task="$OMP_NUM_THREADS" ./bin/gauss_jacobi_mpi_omp

echo "- Data/Hora (Final): $(date)"
