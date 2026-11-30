#!/bin/bash
#SBATCH --job-name=gauss_jacobi_seq_suite
#SBATCH --partition=amd-3tb
#SBATCH --array=0-39%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm-%A_%a.out
#SBATCH --error=slurm-%A_%a.err

set -euo pipefail

task_id=${SLURM_ARRAY_TASK_ID:?Submeta a campanha com scripts/submit_seq_suite.sh}
if (( task_id < 0 || task_id >= 40 )); then
    printf 'Índice fora do intervalo da campanha: %s\n' "$task_id" >&2
    exit 1
fi

matrix_id=$((task_id % 4))
repetition=$((task_id / 4 + 1))
run_dir=$PWD
task_dir="$run_dir/matrix-$matrix_id/rep-$repetition"
result="$task_dir/results_seq.csv"
mkdir -p -- "$task_dir"

if [[ -s "$result" ]]; then
    printf 'Repetição já concluída: %s\n' "$result"
    exit 0
fi

# Uma nova tentativa nunca acrescenta linhas ao CSV de uma anterior.
attempt_dir=$(mktemp -d "$task_dir/.attempt.XXXXXX")
trap 'rm -rf -- "$attempt_dir"' EXIT
mkdir "$attempt_dir/results"
ln -s -- "$run_dir/data" "$attempt_dir/data"
cd "$attempt_dir"

printf 'Início: %s | Nó: %s | Matriz: %d | Repetição: %d/10\n' \
    "$(date -Is)" "$(hostname)" "$matrix_id" "$repetition"
METHOD=0 MATRIX="$matrix_id" "$run_dir/gauss_jacobi_seq"

csv=results/results_seq_b.csv
if [[ ! -f "$csv" || $(wc -l < "$csv") -ne 2 ]]; then
    printf 'O solver não gerou um CSV com cabeçalho e uma linha de resultado.\n' >&2
    exit 1
fi

mv -- "$csv" "$result"
printf 'Fim: %s | Resultado: %s\n' "$(date -Is)" "$result"
