#!/bin/bash
#SBATCH --job-name=gauss_jacobi_omp_gpu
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

# Carrega NVIDIA HPC SDK (nvc) para offloading em GPU (priorizando a versão padrão 24.11)
if ! command -v nvc >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    for mod in \
        compilers/nvidia/nvhpc/24.11 \
        nvhpc/24.9-gcc-12.3.0-gmnhzen \
        compilers/nvidia/nvhpc/22.5; do
        module purge >/dev/null 2>&1 || true
        if module load "$mod" >/dev/null 2>&1 && command -v nvc >/dev/null 2>&1; then
            echo "Módulo NVHPC carregado: $mod"
            break
        fi
    done
fi

# Fallback para caminhos padrão do NVIDIA HPC SDK caso não esteja em módulo
if ! command -v nvc >/dev/null 2>&1; then
    for dir in /opt/nvidia/hpc_sdk/Linux_x86_64/*/compilers/bin; do
        if [ -x "$dir/nvc" ]; then
            export PATH="$dir:$PATH"
            break
        fi
    done
fi

if ! command -v nvc >/dev/null 2>&1; then
    echo "AVISO: compilador 'nvc' (NVIDIA HPC SDK) não encontrado. Módulos de compiladores no nó:" >&2
    module -t spider 2>&1 | grep -iE 'compilers|nvhpc|hpc_sdk|pgi|llvm|clang|cuda' >&2 || true
else
    # Gera um localrc temporário para o nó atual caso o módulo compartilhado não tenha sido configurado
    NVC_BIN_DIR=$(dirname "$(command -v nvc)")
    if [ -x "$NVC_BIN_DIR/makelocalrc" ]; then
        LOCALRC_DIR=$(mktemp -d)
        "$NVC_BIN_DIR/makelocalrc" -d "$LOCALRC_DIR" -x >/dev/null 2>&1 || true
        RC_FILE=$(find "$LOCALRC_DIR" -maxdepth 1 -type f -name 'localrc*' | head -n 1 || true)
        if [ -n "$RC_FILE" ]; then
            export NVLOCALRC="$RC_FILE"
            export NVHPC_LOCALRC="$RC_FILE"
            echo "localrc configurado em: $NVLOCALRC"
        fi
    fi
fi

# Força recompilação limpa para garantir uso do compilador carregado
rm -f bin/gauss_jacobi_omp_gpu
make omp_gpu

echo "================================================================="
echo "EXECUÇÃO (OPENMP OFFLOADING - GPU)"
echo "Início: $(date)"
echo "================================================================="

if [ -n "${MATRIX:-}" ]; then
    ./bin/gauss_jacobi_omp_gpu "$MATRIX"
else
    for ID in 0 1 2; do
        MATRIX="$ID" ./bin/gauss_jacobi_omp_gpu
    done

    MATRIX=3 MAX_ITER="${MAX_ITER:-155000}" TOL="${TOL:-0.0}" ./bin/gauss_jacobi_omp_gpu
fi

echo "Fim: $(date)"
