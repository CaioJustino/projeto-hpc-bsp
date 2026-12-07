#!/bin/bash
#SBATCH --job-name=gauss_jacobi_cuda
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=output/%j.out
#SBATCH --error=errors/%j.err

set -euo pipefail

# Inicializa o sistema de módulos caso não esteja carregado no shell batch
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    [ -f /etc/profile.d/lmod.sh ] && source /etc/profile.d/lmod.sh
fi

# Busca nvcc testando os módulos disponíveis no NPAD e variáveis de ambiente CUDA
if ! command -v nvcc >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    for mod in \
        compilers/nvidia/cuda/12.6 \
        libraries/cuda/12.6 \
        cuda/12.6.2-gcc-8.5.0-ccowvbs \
        cuda/12.6.2-gcc-8.5.0-ehvl44c \
        compilers/nvidia/nvhpc/24.11 \
        compilers/nvidia/nvhpc/22.5 \
        compilers/nvidia/cuda/11.7; do
        module purge >/dev/null 2>&1 || true
        if module load "$mod" >/dev/null 2>&1; then
            for cand in \
                "$(command -v nvcc 2>/dev/null || true)" \
                "${CUDA_HOME:-}/bin/nvcc" \
                "${CUDA_PATH:-}/bin/nvcc" \
                "${CUDA_ROOT:-}/bin/nvcc" \
                "${CUDA_DIR:-}/bin/nvcc" \
                "${NVHPC_ROOT:-}/cuda/bin/nvcc"; do
                if [ -n "$cand" ] && [ -x "$cand" ]; then
                    export PATH="$(dirname "$cand"):$PATH"
                    echo "Módulo CUDA carregado: $mod ($cand)"
                    break 2
                fi
            done
        fi
    done
fi

# Fallback direto nos diretórios compartilhados do NPAD/sistema
if ! command -v nvcc >/dev/null 2>&1; then
    FOUND_NVCC=$(find /opt/npad /opt/nvidia /usr/local -maxdepth 6 -name nvcc -type f -executable 2>/dev/null | head -n 1 || true)
    if [ -n "$FOUND_NVCC" ]; then
        export PATH="$(dirname "$FOUND_NVCC"):$PATH"
        echo "nvcc encontrado via busca direta: $FOUND_NVCC"
    fi
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERRO: compilador 'nvcc' não encontrado." >&2
    echo "PATH atual: $PATH" >&2
    env | grep -iE 'cuda|nvhpc' >&2 || true
    exit 1
fi

echo "Usando nvcc: $(command -v nvcc)"
nvcc --version

rm -f bin/gauss_jacobi_cuda
make cuda

echo "================================================================="
echo "EXECUÇÃO (CUDA NATIVO - GPU)"
echo "Início: $(date)"
echo "================================================================="

if [ -n "${MATRIX:-}" ]; then
    ./bin/gauss_jacobi_cuda "$MATRIX"
else
    for ID in 0 1 2; do
        MATRIX="$ID" ./bin/gauss_jacobi_cuda
    done

    MATRIX=3 MAX_ITER="${MAX_ITER:-155000}" TOL="${TOL:-0.0}" ./bin/gauss_jacobi_cuda
fi

echo "Fim: $(date)"
