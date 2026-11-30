#!/bin/bash

set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$project_dir"

make all data
mkdir -p results/seq-suite
run_dir=$(mktemp -d "$project_dir/results/seq-suite/run.XXXXXX")

# Todas as tarefas usam a cópia do executável e dos vetores b feita na submissão.
cp -- bin/gauss_jacobi_seq scripts/job_seq_suite.sh "$run_dir/"
mkdir -- "$run_dir/data"
cp -R -- data/bs "$run_dir/data/"
for vector in "$run_dir"/data/bs/*.mtx; do
    matrix_name=${vector##*/}
    ln -s -- "$project_dir/data/$matrix_name" "$run_dir/data/$matrix_name"
done

printf 'Diretório da campanha: %s\n' "$run_dir"
sbatch "$@" --chdir="$run_dir" "$run_dir/job_seq_suite.sh"
