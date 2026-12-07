#!/bin/bash
#SBATCH --job-name=gauss_jacobi_seq
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=output/%j.out
#SBATCH --error=errors/%j.err

set -euo pipefail

make seq

echo "================================================================="
echo "EXECUÇÃO (SEQUENCIAL - BASELINE)"
echo "Início: $(date)"
echo "================================================================="

# Permite escolher uma matriz específica via sbatch --export=ALL,MATRIX=0
if [ -n "${MATRIX:-}" ]; then
    ./bin/gauss_jacobi_seq "$MATRIX"
else
    # Matrizes de convergência completa (0: bcsstk21, 1: memplus, 2: add20)
    for ID in 0 1 2; do
        MATRIX="$ID" ./bin/gauss_jacobi_seq
    done

    # Matriz de grande porte (3: thermal2) calibrada para ~1 hora no sequencial (155.000 iterações)
    MATRIX=3 MAX_ITER="${MAX_ITER:-155000}" TOL="${TOL:-0.0}" ./bin/gauss_jacobi_seq
fi

echo "Fim: $(date)"