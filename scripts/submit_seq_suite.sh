#!/bin/bash

set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$project_dir"

make all data
mkdir -p results/seq-suite
run_dir=$(mktemp -d "$project_dir/results/seq-suite/run.XXXXXX")

# Todas as tarefas usam o mesmo executável, mesmo que o projeto seja recompilado.
cp -- bin/gauss_jacobi_seq scripts/job_seq_suite.sh "$run_dir/"
ln -s -- "$project_dir/data" "$run_dir/data"

printf 'Diretório da campanha: %s\n' "$run_dir"
sbatch "$@" --chdir="$run_dir" "$run_dir/job_seq_suite.sh"
