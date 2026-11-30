#!/bin/bash
#SBATCH --job-name=gauss_jacobi_seq
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=output/%j.out
#SBATCH --error=errors/%j.err
#SBATCH --chdir=/home/cvajustino/projeto-hpc-bsp

set -e

make

echo "EXECUÇÃO (SEQUENCIAL)"
echo ""
echo "- Data/Hora (Início): $(date)"

./bin/gauss_jacobi_seq

echo "- Data/Hora (Final): $(date)"
